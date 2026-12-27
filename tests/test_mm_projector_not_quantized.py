# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


import pytest

from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES

PROJECTOR = ["mm_projector.proj.0", "mm_projector.proj.2",
             "model.mm_projector.in_proj", "model.mm_projector.out_proj"]
OTHERS_CONVERT = ["language_model.model.layers.1.mlp.shared_experts.gate_proj",
                  "language_model.model.layers.0.self_attn.q_a_proj"]


def _should_convert_module():
    module = pytest.importorskip("transformers.quantizers.quantizers_utils")
    function = getattr(module, "should_convert_module", None)
    if function is None:
        pytest.skip(reason = "transformers < 5.0 has no should_convert_module")
    return function


def _legacy_skip(full_name, keys):
    # transformers 4.x replace_with_bnb_linear matching.
    return any((key + "." in full_name) or (key == full_name) for key in keys)


@pytest.mark.parametrize("name", PROJECTOR)
def test_mm_projector_is_kept_in_full_precision_legacy_match(name):
    assert _legacy_skip(name, SKIP_QUANTIZATION_MODULES), name


@pytest.mark.parametrize("name", PROJECTOR)
def test_mm_projector_is_kept_in_full_precision(name):
    assert not _should_convert_module()(name, SKIP_QUANTIZATION_MODULES), name


@pytest.mark.parametrize("name", OTHERS_CONVERT)
def test_decoder_linears_still_convert_legacy_match(name):
    assert not _legacy_skip(name, SKIP_QUANTIZATION_MODULES), name


@pytest.mark.parametrize("name", OTHERS_CONVERT)
def test_decoder_linears_still_convert(name):
    assert _should_convert_module()(name, SKIP_QUANTIZATION_MODULES), name
