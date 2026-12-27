# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Without with_kwargs=True, Qwen3-VL/Qwen3.5 hooks raise TypeError."""

import torch

from unsloth_zoo.peft_utils import requires_grad_for_gradient_checkpointing


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lora = torch.nn.Linear(4, 4)

    def forward(self, hidden_states):
        return self.lora(hidden_states)


class _Tower(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = torch.nn.ModuleList([_Block(), _Block()])

    def get_input_embeddings(self):
        raise NotImplementedError

    def forward(self, hidden_states = None):
        for blk in self.blocks:
            hidden_states = blk(hidden_states)
        return hidden_states


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.visual = _Tower()

    def forward(self, hidden_states = None):
        return self.visual(hidden_states = hidden_states)


def test_kept_kwargs_pre_hook_still_gets_kwargs():
    model = _Model()
    for p in model.parameters():
        p.requires_grad_(True)
    seen = []

    def make_inputs_embeds_require_grads(module, args, kwargs):
        seen.append(sorted(kwargs))
        return None

    model.visual.register_forward_pre_hook(make_inputs_embeds_require_grads, with_kwargs = True)
    requires_grad_for_gradient_checkpointing(model)
    names = [getattr(h, "__name__", "") for h in model.visual._forward_pre_hooks.values()]
    assert "requires_grad_pre_hook" in names, names
    model(hidden_states = torch.randn(2, 4))
    assert seen == [["hidden_states"]], seen
