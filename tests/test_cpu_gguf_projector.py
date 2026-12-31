# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The CPU GGUF export of a vision model writes its projector (mmproj) file, or says that the vision part is missing."""

import json
import os
from types import SimpleNamespace

import pytest
import torch

from unsloth_zoo import llama_cpp
from unsloth_zoo.cpu import loader

VISION = {"architectures": ["Gemma3ForConditionalGeneration"], "vision_config": {"depth": 2}, "text_config": {}}
TEXT = {"architectures": ["LlamaForCausalLM"]}
KNOWN = {"supported_text_archs": {"LlamaForCausalLM"}, "supported_vision_archs": {"Gemma3ForConditionalGeneration"}}


@pytest.fixture
def export(tmp_path, monkeypatch):
    def run(config, methods, model = None, projector = True):
        asked = []

        def save_merged(model, folder, *args, **kwargs):
            os.makedirs(folder)
            with open(os.path.join(folder, "config.json"), "w") as f:
                json.dump(config, f)

        def convert(model_name, input_folder, quantization_type, is_vlm = False, **kwargs):
            asked.append(is_vlm)
            assert {key: kwargs[key] for key in KNOWN if key in kwargs} == (KNOWN if is_vlm else {})
            files = [f"{model_name}.{quantization_type.upper()}.gguf"]
            if is_vlm and projector:
                files.append(f"{model_name}.BF16-mmproj.gguf")
            for file in files:
                open(file, "w").close()
            return files, is_vlm and projector

        monkeypatch.setattr(loader, "_save_merged", save_merged)
        monkeypatch.setattr(loader, "_patched_converter", lambda converter: (converter, KNOWN))
        monkeypatch.setattr(loader, "_loaded_remote_code", lambda *args: False)
        monkeypatch.setattr(llama_cpp, "install_llama_cpp", lambda **kwargs: ("quantizer", "converter"))
        monkeypatch.setattr(llama_cpp, "convert_to_gguf", convert)
        monkeypatch.setattr(llama_cpp, "quantize_gguf", lambda first, target, *a, **k: open(target, "w").close())
        folder = str(tmp_path / "model")
        files = loader._save_gguf(model or SimpleNamespace(), folder, None, methods, None)
        assert all(os.path.isfile(file) for file in files)
        on_disk = {name for name in os.listdir(folder) if name.endswith(".gguf")}
        assert on_disk == {os.path.basename(file) for file in files}
        return [os.path.basename(file) for file in files], asked
    return run


@pytest.mark.parametrize("methods, text", [
    (["f16"], ["model.F16.gguf"]),
    (["q4_k_m"], ["model.Q4_K_M.gguf"]),
    (["bf16", "q4_k_m"], ["model.BF16.gguf", "model.Q4_K_M.gguf"]),
    (["q4_k_m", "f16"], ["model.Q4_K_M.gguf", "model.F16.gguf"]),
])
def test_a_vision_model_gets_one_projector_file(export, methods, text):
    files, asked = export(VISION, methods)
    assert files == [*text, "mmproj-model.BF16.gguf"]
    assert asked == [True] + [False] * (len(asked) - 1)


def test_a_text_model_is_converted_as_before(export, capsys):
    assert export(TEXT, ["q4_k_m"]) == (["model.Q4_K_M.gguf"], [False])
    assert "vision" not in capsys.readouterr().out


@pytest.mark.parametrize("text, vision, expected", [
    ({"A"}, {"B"}, {"supported_text_archs": {"A"}, "supported_vision_archs": {"B"}}), (set(), {"B"}, {}), (None, None, {}),
])
def test_the_converter_decides_with_its_own_architectures(tmp_path, monkeypatch, text, vision, expected):
    script = tmp_path / "convert_hf_to_gguf.py"
    script.write_text("")
    monkeypatch.setattr(llama_cpp, "_download_convert_hf_to_gguf", lambda: ("patched.py", text, vision))
    assert loader._patched_converter(str(script)) == ("patched.py", expected)


def test_the_checkpoint_config_is_read_without_a_hub_request(monkeypatch):
    from transformers import PretrainedConfig
    seen = {}
    monkeypatch.setattr(PretrainedConfig, "get_config_dict",
                        classmethod(lambda cls, name, **kwargs: (seen.update(kwargs) or {"model_type": "gemma3_text"}, {})))
    config = loader._checkpoint_config("org/model", {"revision": "abc"}, {"cache_dir": "c", "local_files_only": False})
    assert config == {"model_type": "gemma3_text"}
    assert seen == {"revision": "abc", "cache_dir": "c", "local_files_only": True}


class _Lora(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(2, 2)})


def _model(*names):
    model = torch.nn.Module()
    for name in names:
        model.add_module(name, _Lora())
    return model


def test_a_lora_on_the_vision_part_alone_is_not_exported_without_it(export, tmp_path):
    with pytest.raises(RuntimeError, match = "trained only the vision / audio layers"):
        export(VISION, ["f16"], model = _model("vision_tower"), projector = False)
    assert not [name for name in os.listdir(tmp_path / "model") if name.endswith(".gguf")]


def test_the_other_loras_are_exported(export):
    assert len(export(VISION, ["f16"], model = _model("vision_tower"))[0]) == 2


def test_a_lora_on_both_parts_keeps_the_text_file(export):
    assert len(export(VISION, ["f16"], model = _model("vision_tower", "language_model"), projector = False)[0]) == 1


@pytest.mark.parametrize("config, nested", [
    (SimpleNamespace(vision_config = SimpleNamespace()), True), (SimpleNamespace(), False),
    ({"model_type": "qwen3_5", "vision_config": {"depth": 2}}, True), ({"model_type": "qwen3_5_text"}, False), ({}, False),
])
def test_an_export_of_the_text_part_alone_says_so(export, capsys, config, nested):
    model = loader._text_part_of(config, torch.nn.Module())
    export(TEXT, ["f16"], model = model)
    assert ("no vision / audio part" in capsys.readouterr().out) is nested


def test_the_merged_config_names_its_class():
    class Outer:
        def __init__(self, text_config):
            self.__dict__.update(text_config = text_config, architectures = None)

    for config, expected in ((Outer({}), ["Module"]), (SimpleNamespace(architectures = None), None)):
        loader._keep_own_class_name(config, torch.nn.Module())
        assert vars(config)["architectures"] == expected
