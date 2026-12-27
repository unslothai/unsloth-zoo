# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""PaliGemma 1 has no softcap, so keep getattr (transformers 5.23)."""
import types

from unsloth_zoo.compiler import apply_fused_lm_head, fixup_fused_lm_head

FORWARD = '''
def forward(self, input_ids=None, labels=None, logits_to_keep=0, **kwargs):
    outputs = self.model(input_ids=input_ids, **kwargs)
    hidden_states = outputs[0]
    hidden_states = slice_logits_to_keep(hidden_states, logits_to_keep)
    logits = self.lm_head(hidden_states)
    final_logit_softcapping = getattr(self.config.get_text_config(), "final_logit_softcapping", None)
    if final_logit_softcapping is not None:
        logits = logits / final_logit_softcapping
        logits = torch.tanh(logits)
        logits = logits * final_logit_softcapping

    loss = None
    if labels is not None:
        loss = self.loss_function(
            logits=logits, labels=labels, vocab_size=self.config.text_config.vocab_size, **kwargs
        )

    return PaliGemmaCausalLMOutputWithPast(loss=loss, logits=logits)
'''

SOFTCAP = 'getattr(self.config.get_text_config(),"final_logit_softcapping",None)'


def test_the_getattr_softcap_is_fused():
    fused_source, fused = apply_fused_lm_head(fixup_fused_lm_head(FORWARD))
    assert fused, "the PaliGemma softcap form no longer reaches the fused lm_head + CE path"
    assert f"logits = logits / ({SOFTCAP})" in fused_source


def test_the_softcap_expression_is_safe_without_the_field():
    without = types.SimpleNamespace(config = types.SimpleNamespace(get_text_config = lambda: types.SimpleNamespace()))
    with_cap = types.SimpleNamespace(
        config = types.SimpleNamespace(get_text_config = lambda: types.SimpleNamespace(final_logit_softcapping = 30.0))
    )
    assert eval(SOFTCAP, {}, {"self": without}) is None
    assert eval(SOFTCAP, {}, {"self": with_cap}) == 30.0
