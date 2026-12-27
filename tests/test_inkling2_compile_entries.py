# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import importlib

import pytest

from unsloth_zoo.compiler import DISABLE_COMPILE_MODULES

_CLASSES = {
    "inkling2": "Inkling2BlockAttentionResidual",
    "inkling2_loop": "Inkling2LoopBlockAttentionResidual",
}


@pytest.mark.parametrize("model_type", sorted(_CLASSES))
def test_block_attention_residual_is_not_compiled(model_type):
    name = _CLASSES[model_type]
    assert name in DISABLE_COMPILE_MODULES
    # Matching is by suffix.
    assert not any("MessageAttentionResidual".endswith(x) for x in DISABLE_COMPILE_MODULES)
    try:
        modeling = importlib.import_module(f"transformers.models.{model_type}.modeling_{model_type}")
    except ImportError:
        pytest.skip(f"transformers without {model_type}")
    assert hasattr(modeling, name), f"{name} renamed upstream: update DISABLE_COMPILE_MODULES"
