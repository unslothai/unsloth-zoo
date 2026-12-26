# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Scale and softcap change sampling and logprobs, not greedy."""
import re

import unsloth_zoo.compiler as compiler_module


def _template_source() -> str:
    import inspect
    return inspect.getsource(compiler_module)


def test_every_inference_branch_applies_the_softcap():
    src = _template_source()
    marker = "elif labels is None:"
    assert src.count(marker) >= 1, "inference branch template disappeared"

    for match in re.finditer(re.escape(marker), src):
        tail = src[match.end(): match.end() + 2000]
        head_call = tail.find("logits = self.lm_head(")
        assert head_call != -1, "inference arm no longer calls the lm_head"
        arm = tail[head_call:]
        for stop in ("\nelif ", "\nelse:"):
            cut = arm.find(stop)
            if cut != -1:
                arm = arm[:cut]
        assert "torch.tanh(logits)" in arm, (
            "an inference arm returns logits without applying the softcap; "
            "the training arms below it do, so the two disagree"
        )


def test_training_and_inference_use_the_same_transform_order():
    src = _template_source()
    order = re.compile(
        r"logits = logits \* \(\\\\2\).*?logits = logits / \(\\\\3\).*?torch\.tanh\(logits\)",
        re.S,
    )
    assert order.search(src), "logit transform order changed in the templates"
