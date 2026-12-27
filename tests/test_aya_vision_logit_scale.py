# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import inspect
import re

import pytest

aya = pytest.importorskip("transformers.models.aya_vision.modeling_aya_vision")
from unsloth_zoo import compiler  # noqa: E402

NAME = "AyaVisionForConditionalGeneration"


def _compiled_source(fix):
    source = compiler.fixup_fused_lm_head(inspect.getsource(aya.AyaVisionForConditionalGeneration.forward))
    if fix:
        source = compiler.fixup_dropped_logit_scale(source, NAME)
    out, _ = compiler.apply_fused_lm_head(source, NAME)
    return out


def test_premise_upstream_forward_has_no_logit_scale():
    source = inspect.getsource(aya.AyaVisionForConditionalGeneration.forward)
    if "logit_scale" in source:
        # transformers 5.27+ applies the scale itself; the fixup must leave it alone.
        fixed = compiler.fixup_fused_lm_head(source)
        assert compiler.fixup_dropped_logit_scale(fixed, NAME) == fixed
        return
    assert "logit_scale" not in source


def test_fused_loss_and_logits_carry_the_text_logit_scale():
    out = _compiled_source(fix = True)
    assert "unsloth_fused_ce_loss" in out
    scale = re.findall(r"logit_scale_multiply\s*=\s*\(([^)]*)\)", out)
    assert scale and all(s == "self.config.text_config.logit_scale" for s in scale)
    assert "logits = logits * (self.config.text_config.logit_scale)" in out


def test_other_models_and_already_scaled_sources_are_untouched():
    source = inspect.getsource(aya.AyaVisionForConditionalGeneration.forward)
    assert compiler.fixup_dropped_logit_scale(source, "LlavaForConditionalGeneration") == source
    scaled = source.replace("logits = self.lm_head(", "logit_scale = 1\n        logits = self.lm_head(")
    assert compiler.fixup_dropped_logit_scale(scaled, NAME) == scaled


@pytest.mark.parametrize("logit_scale", [0.25, 0.0625])
def test_rl_scorers_read_the_scale_the_compiled_forward_applies(logit_scale):
    from transformers import AyaVisionConfig
    from unsloth_zoo.device_map_planner import detect_logit_transforms

    config = AyaVisionConfig()
    config.text_config.logit_scale = logit_scale
    assert detect_logit_transforms(config)["logit_scale_multiply"] == logit_scale
