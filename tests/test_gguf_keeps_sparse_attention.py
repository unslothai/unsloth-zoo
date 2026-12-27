# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""An older llama.cpp copy must still write the sparse attention layers of Qwen3.8-Flash-Next into the GGUF."""

import pytest

from unsloth_zoo import llama_cpp

OLD = '''class Model:
    def ratios(self, layer_types, ratio, n_layer):
        return (
            [ratio if layer_types[i] == "full_attention" else 0 for i in range(n_layer)]
        )
'''


@pytest.mark.parametrize("name", ["full_attention", "indexed_attention"])
def test_both_names_of_the_layer_count(tmp_path, name):
    path = tmp_path / "conversion" / "qwen4exp.py"
    path.parent.mkdir()
    path.write_text(OLD, encoding = "utf-8")
    llama_cpp._patch_old_qwen38_flash_converter(str(tmp_path))
    scope = {}
    exec(path.read_text(encoding = "utf-8"), scope)
    assert scope["Model"]().ratios(["linear_attention"] * 3 + [name], 4, 4) == [0, 0, 0, 4]
    # A copy that is right already keeps its bytes and its time, which is part of the converter's cache key.
    before = path.read_bytes(), path.stat().st_mtime_ns
    llama_cpp._patch_old_qwen38_flash_converter(str(tmp_path))
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


def test_a_copy_without_the_model_is_left_alone(tmp_path):
    llama_cpp._patch_old_qwen38_flash_converter(str(tmp_path))
    assert not list(tmp_path.iterdir())
