# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch

from unsloth_zoo.peft_utils import requires_grad_for_gradient_checkpointing


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora = torch.nn.Linear(4, 4)
        self.fail = False

    def forward(self, hidden_states):
        if self.fail:
            raise RuntimeError("boom")
        return self.lora(hidden_states)


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _Block()

    def forward(self, hidden_states):
        return self.block(hidden_states)


def _prepared_model():
    model = _Model()
    for p in model.parameters():
        p.requires_grad_(True)
    calls = {"always": 0, "plain": 0}

    def always(module, args, output):
        calls["always"] += 1

    def plain(module, args, output):
        calls["plain"] += 1

    model.block.register_forward_hook(always, always_call = True)
    model.block.register_forward_hook(plain)
    requires_grad_for_gradient_checkpointing(model)
    return model, calls


def test_always_call_hook_still_runs_when_forward_raises():
    model, calls = _prepared_model()
    model.block.fail = True
    with pytest.raises(RuntimeError, match = "boom"):
        model(torch.randn(2, 4))
    assert calls == {"always": 1, "plain": 0}, calls


def test_hooks_still_run_after_a_good_forward():
    model, calls = _prepared_model()
    model(torch.randn(2, 4))
    assert calls == {"always": 1, "plain": 1}, calls
    assert set(model.block._forward_hooks_always_called) <= set(model.block._forward_hooks)
