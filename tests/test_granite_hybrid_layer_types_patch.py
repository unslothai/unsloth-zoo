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

"""transformers 5 writes Granite hybrid layer_types as linear_attention / full_attention; the converter knew "attention" only."""
import importlib.util
import sys
from pathlib import Path

import pytest

from test_convert_hf_to_gguf_patcher import _load_llama_cpp_module

_SOURCE = b'''class GraniteHybridModel:
    def __init__(self, hparams):
        self.hparams = hparams

    def get_attn_layers(self):
        if layer_types := self.hparams.get("layer_types"):
            return [
                i for i, typ in enumerate(layer_types)
                if typ == "attention"
            ]
        return self.hparams["attn_layer_indices"]
'''


def _llama_cpp():
    return _load_llama_cpp_module()


def _tree(tmp_path, source = _SOURCE):
    (tmp_path / "conversion").mkdir()
    (tmp_path / "conversion" / "granite.py").write_bytes(source)
    return tmp_path


def _attn_layers(root, hparams):
    spec = importlib.util.spec_from_file_location("granite_under_test", Path(root) / "conversion" / "granite.py")
    module = importlib.util.module_from_spec(spec)
    dont_write, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = dont_write
    return module.GraniteHybridModel(hparams).get_attn_layers()


@pytest.mark.parametrize("names, expected", [
    (["mamba", "attention", "mamba"], [1]),
    (["linear_attention", "full_attention", "linear_attention"], [1]),
    (["full_attention"] * 3, [0, 1, 2]),
    (["attention"] * 3, [0, 1, 2]),
    (["linear_attention"] * 3, []),
])
def test_both_name_sets_give_the_same_attention_layers(tmp_path, names, expected):
    root = _tree(tmp_path)
    assert _llama_cpp()._patch_granite_layer_types(str(root)) == "applied"
    assert _attn_layers(root, {"layer_types": names}) == expected


def test_index_based_configs_are_untouched(tmp_path):
    root = _tree(tmp_path)
    _llama_cpp()._patch_granite_layer_types(str(root))
    assert _attn_layers(root, {"attn_layer_indices": [2]}) == [2]


def test_idempotent(tmp_path):
    root = _tree(tmp_path)
    patch = _llama_cpp()._patch_granite_layer_types
    assert patch(str(root)) == "applied"
    content = (root / "conversion" / "granite.py").read_bytes()
    assert patch(str(root)) == "already-applied"
    assert (root / "conversion" / "granite.py").read_bytes() == content


@pytest.mark.parametrize("source", [None, b"# another layout\n"])
def test_missing_target_is_left_alone(tmp_path, source):
    root = tmp_path if source is None else _tree(tmp_path, source)
    assert _llama_cpp()._patch_granite_layer_types(str(root)) == "pattern-missing"


@pytest.mark.parametrize("just_clone_repo", [True, False])
def test_reused_install_is_patched_for_lora_export(tmp_path, monkeypatch, just_clone_repo):
    llama_cpp = _llama_cpp()
    root = _tree(tmp_path)
    for name in ("src", "ggml", "common"):
        (root / name).mkdir()
    (root / "convert_lora_to_gguf.py").write_text("")

    def check(llama_cpp_folder):
        if just_clone_repo:
            raise RuntimeError("no binaries")
        return "quantizer", "converter"

    monkeypatch.setattr(llama_cpp, "check_llama_cpp", check)
    monkeypatch.setattr(llama_cpp, "_ensure_converter_python_deps", lambda **kwargs: None)
    llama_cpp.install_llama_cpp(llama_cpp_folder = str(root), just_clone_repo = just_clone_repo)
    assert _attn_layers(root, {"layer_types": ["linear_attention", "full_attention"]}) == [1]
