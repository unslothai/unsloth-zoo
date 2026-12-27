# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""An older llama.cpp copy must still know the layers whose names Transformers changed."""

import pytest

from unsloth_zoo import llama_cpp

QWEN = '''def layers(layer_types, ratio = 4):
    n_layer = len(layer_types)
    return (
        [ratio if layer_types[i] == "full_attention" else 0 for i in range(n_layer)]
    )
'''
NEMOTRON = '''def layers(pattern):
    ssm = [i for i, val in enumerate(pattern) if val == "mamba"]
    return ssm, [i for i, val in enumerate(pattern) if val == "attention"]
'''


def _converter(tmp_path, name, source):
    path = tmp_path / "conversion" / name
    path.parent.mkdir()
    path.write_text(source, encoding = "utf-8")
    return path


@pytest.fixture
def warnings(monkeypatch):
    seen = []
    monkeypatch.setattr(llama_cpp.logger, "warning", lambda message, *args, **kwargs: seen.append(message))
    return seen


@pytest.mark.parametrize("name, source, layers, expected", [
    ("qwen4exp.py", QWEN, ["linear_attention"] * 3 + ["full_attention"], [0, 0, 0, 4]),
    ("qwen4exp.py", QWEN, ["linear_attention"] * 3 + ["qwen_sparse_attention"], [0, 0, 0, 4]),
    ("qwen4exp.py", QWEN, ["linear_attention"] * 3 + ["indexed_attention"], [0, 0, 0, 4]),
    ("nemotron.py", NEMOTRON, ["mamba", "moe", "attention"], ([0], [2])),
    ("nemotron.py", NEMOTRON, ["linear_attention", "moe", "full_attention"], ([0], [2])),
])
def test_old_and_new_names_give_the_same_layers(tmp_path, warnings, name, source, layers, expected):
    path = _converter(tmp_path, name, source)
    llama_cpp._patch_old_layer_names(str(tmp_path))
    scope = {}
    exec(path.read_text(encoding = "utf-8"), scope)
    assert scope["layers"](layers) == expected
    # The converter's cache key covers the bytes, or the time when the scan is off.
    before = path.read_bytes(), path.stat().st_mtime_ns
    llama_cpp._patch_old_layer_names(str(tmp_path))
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert warnings == []


def test_a_copy_without_the_models_is_left_alone(tmp_path, warnings):
    llama_cpp._patch_old_layer_names(str(tmp_path))
    assert not list(tmp_path.iterdir()) and warnings == []


def test_an_unknown_text_stays_and_warns(tmp_path, warnings):
    source = QWEN.replace("layer_types[i] ==", "kinds[i] ==")
    path = _converter(tmp_path, "qwen4exp.py", source)
    llama_cpp._patch_old_layer_names(str(tmp_path))
    assert path.read_text(encoding = "utf-8") == source
    assert len(warnings) == 1 and str(path) in warnings[0]


def test_a_read_only_copy_warns_and_the_export_goes_on(tmp_path, warnings, monkeypatch):
    path = _converter(tmp_path, "qwen4exp.py", QWEN)
    def refuse(*args): raise PermissionError("read-only")
    monkeypatch.setattr(llama_cpp, "_atomic_write_bytes", refuse)
    llama_cpp._patch_old_layer_names(str(tmp_path))
    assert path.read_text(encoding = "utf-8") == QWEN
    assert len(warnings) == 1 and "read-only" in warnings[0]


def test_an_installed_copy_is_corrected_for_the_lora_export(tmp_path):
    path = _converter(tmp_path, "nemotron.py", NEMOTRON)
    llama_cpp._with_granite_layer_types_patch(lambda folder: None)(str(tmp_path))
    assert "linear_attention" in path.read_text(encoding = "utf-8")
