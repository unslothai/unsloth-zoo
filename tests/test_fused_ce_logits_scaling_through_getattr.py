# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Lesser General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU Lesser General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""LlavaNext divides by Granite-Vision's logits_scaling through getattr (transformers 5.26); fused lm_head must match."""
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
    ({"logits_scaling": 1.0}, 1.0),   # divides exactly
    ({"logits_scaling": 8.0}, 8.0),   # Granite-Vision
])
def test_the_scaling_expression_matches_transformers(text_config, expected):
    assert eval(SCALING, {}, {"self": _module(**text_config)}) == expected


def test_no_scaling_leaves_logits_untouched_in_every_branch():
    # () is the sentinel the fused source compares against: no division, fused CE kwarg 0.
    value = eval(SCALING, {}, {"self": _module()})
    assert value == ()
    assert (value if value != () else 0) == 0
