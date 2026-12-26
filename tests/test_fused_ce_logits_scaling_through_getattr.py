# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
import types

import pytest

from unsloth_zoo.compiler import apply_fused_lm_head, fixup_fused_lm_head

FORWARD = '''
def forward(self, input_ids=None, labels=None, logits_to_keep=0, **kwargs):
    outputs = self.model(input_ids=input_ids, return_dict=True, **kwargs)

    hidden_states = outputs[0]
    hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)
    logits = self.lm_head(hidden_states)
    # Granite-Vision models map to LlavaNext model class and have scaling
    # Llava-next models have no scaling so we need to accomodate both
    logits_scaling = getattr(self.config.text_config, "logits_scaling", None)
    if logits_scaling is not None and logits_scaling != 1.0:
        logits = logits / logits_scaling

    loss = None
    if labels is not None:
        loss = self.loss_function(
            logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
        )

    return LlavaNextCausalLMOutputWithPast(loss=loss, logits=logits)
'''

SCALING = 'getattr(self.config.text_config,"logits_scaling",None)or()'


def test_the_getattr_logits_scaling_is_fused():
    fused_source, fused = apply_fused_lm_head(fixup_fused_lm_head(FORWARD))
    assert fused, "the LlavaNext logits_scaling form no longer reaches the fused lm_head + CE path"
    assert f"logits = logits / ({SCALING})" in fused_source
    assert f"logit_scale_divide   = ({SCALING}) if ({SCALING}) != () else 0" in fused_source
    assert "logits_scaling = getattr" not in fused_source


def _module(**text_config):
    return types.SimpleNamespace(config = types.SimpleNamespace(text_config = types.SimpleNamespace(**text_config)))


@pytest.mark.parametrize("text_config, expected", [
    ({}, ()),                         # LlavaNext: no field, no scaling
    ({"logits_scaling": None}, ()),
    ({"logits_scaling": 1.0}, 1.0),
    ({"logits_scaling": 8.0}, 8.0),   # Granite-Vision
])
def test_the_scaling_expression_matches_transformers(text_config, expected):
    assert eval(SCALING, {}, {"self": _module(**text_config)}) == expected


def test_no_scaling_leaves_logits_untouched_in_every_branch():
    # () is the no-scaling sentinel the fused source compares against.
    value = eval(SCALING, {}, {"self": _module()})
    assert value == ()
    assert (value if value != () else 0) == 0
