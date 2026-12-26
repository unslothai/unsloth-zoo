# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from unsloth_zoo.peft_utils import requires_grad_for_gradient_checkpointing


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(8, 8, bias = False)

    def forward(self, hidden_states):
        return hidden_states + self.q_proj(hidden_states)


class _Encoder(nn.Module):
    """Mimics DiaEncoder: no get_input_embeddings."""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 8)
        self.layers = nn.ModuleList([_Layer(), _Layer()])

    def forward(self, input_ids):
        hidden_states = self.embedding(input_ids)
        for layer in self.layers:
            hidden_states = checkpoint(layer, hidden_states, use_reentrant = True)
        return hidden_states


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _Encoder()

    def forward(self, input_ids):
        return self.encoder(input_ids)


def test_token_id_tower_gets_gradients_under_reentrant_checkpointing():
    torch.manual_seed(0)
    model = _Model()
    for name, param in model.named_parameters():
        param.requires_grad_("q_proj" in name)
    requires_grad_for_gradient_checkpointing(model)
    model(torch.tensor([[1, 2, 3]])).sum().backward()
    grads = [p.grad for n, p in model.named_parameters() if "q_proj" in n]
    assert all(g is not None and g.abs().sum() > 0 for g in grads)
    requires_grad_for_gradient_checkpointing(model)
    assert len(model.encoder.embedding._forward_hooks) == 1
