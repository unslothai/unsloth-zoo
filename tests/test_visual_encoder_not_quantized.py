# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


import pytest

from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES

VISUAL = ["model.visual.blocks.0.attn.qkv", "model.visual.blocks.26.mlp.linear_fc2",
          "model.visual.merger.linear_fc1", "visual.blocks.0.mlp.fc1",
          "thinker.visual.blocks.0.attn.proj"]
OTHERS_CONVERT = ["model.language_model.layers.0.self_attn.q_proj",
                  "model.language_model.layers.3.mlp.gate_proj",
                  "model.layers.0.self_attn.o_proj"]


def _should_convert_module():
    module = pytest.importorskip("transformers.quantizers.quantizers_utils")
    # Nested names need zoo's component matcher, installed on import, not test order.
    pytest.importorskip("unsloth_zoo.patching_utils")
    function = getattr(module, "should_convert_module", None)
    if function is None:
        pytest.skip(reason = "transformers < 5.0 has no should_convert_module")
    return function


def _legacy_skip(full_name, keys):
    return any((key + "." in full_name) or (key == full_name) for key in keys)


@pytest.mark.parametrize("name", VISUAL)
def test_visual_is_kept_in_full_precision_legacy_match(name):
    assert _legacy_skip(name, SKIP_QUANTIZATION_MODULES), name


@pytest.mark.parametrize("name", VISUAL)
def test_visual_is_kept_in_full_precision(name):
    assert not _should_convert_module()(name, SKIP_QUANTIZATION_MODULES), name


@pytest.mark.parametrize("name", OTHERS_CONVERT)
def test_decoder_linears_still_convert_legacy_match(name):
    assert not _legacy_skip(name, SKIP_QUANTIZATION_MODULES), name


@pytest.mark.parametrize("name", OTHERS_CONVERT)
def test_decoder_linears_still_convert(name):
    assert _should_convert_module()(name, SKIP_QUANTIZATION_MODULES), name
