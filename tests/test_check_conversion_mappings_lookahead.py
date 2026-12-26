# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


import pytest

from unsloth_zoo.patching_utils import check_conversion_mappings

QWEN_VL_MAPPING = {
    "^visual": "model.visual",
    r"^model(?!\.(language_model|visual))": "model.language_model",
}

# From unsloth/Qwen2.5-VL-72B-Instruct-unsloth-bnb-4bit.
SKIP = [
    "lm_head",
    "visual.merger.mlp",
    "model.layers.7.self_attn.o_proj",
    "model.layers.33.self_attn.o_proj",
]


class _QwenVL:
    _checkpoint_conversion_mapping = QWEN_VL_MAPPING


@pytest.mark.parametrize("name", [
    "model.language_model.layers.7.self_attn.o_proj",
    "model.language_model.layers.33.self_attn.o_proj",
])
def test_old_layout_language_skip_module_is_matched(name):
    assert check_conversion_mappings(_QwenVL, name, SKIP)


@pytest.mark.parametrize("name", [
    "model.language_model.layers.8.self_attn.o_proj",
    "model.language_model.layers.7.self_attn.q_proj",
    "model.language_model.layers.17.self_attn.o_proj",
])
def test_other_language_linears_still_convert(name):
    assert not check_conversion_mappings(_QwenVL, name, SKIP)


def test_old_layout_visual_skip_module_is_still_matched():
    assert check_conversion_mappings(_QwenVL, "model.visual.merger.mlp.0", SKIP)


def test_real_class_mapping_if_present():
    transformers = pytest.importorskip("transformers")
    cls = getattr(transformers, "Qwen2_5_VLForConditionalGeneration", None)
    if not getattr(cls, "_checkpoint_conversion_mapping", None):
        pytest.skip(reason = "transformers 5 moved conversion mappings out of the class")
    assert check_conversion_mappings(cls, "model.language_model.layers.7.self_attn.o_proj", SKIP)
