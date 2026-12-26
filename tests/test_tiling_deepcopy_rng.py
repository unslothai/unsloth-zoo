# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""A deepcopy decides RNG preservation from its own dropout state."""
import copy

import pytest
import torch

from unsloth_zoo.tiled_mlp import patch_mlp

HIDDEN = 16


class _MLP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj = torch.nn.Linear(HIDDEN, 4 * HIDDEN, bias = False)
        self.dropout = torch.nn.Dropout(0.25)
        self.down_proj = torch.nn.Linear(4 * HIDDEN, HIDDEN, bias = False)

    def forward(self, x):
        return self.down_proj(self.dropout(torch.nn.functional.gelu(self.up_proj(x))))
pass


@pytest.mark.parametrize("target_arctic", [True, False])
def test_training_deepcopy_of_eval_original_replays_dropout(target_arctic):
    torch.manual_seed(0)
    original = _MLP()
    patch_mlp(original, target_arctic = target_arctic, target_gb = 1e-6, padded_length = HIDDEN)
    original.eval()
    copied = copy.deepcopy(original).train()
    reference = _MLP()
    reference.load_state_dict(copied.state_dict())
    reference.train()

    torch.manual_seed(2)
    x = torch.randn(2, 32, HIDDEN)
    grad_out = torch.randn(2, 32, HIDDEN)

    torch.manual_seed(3)
    x_ref = x.clone().requires_grad_(True)
    tiles = [reference(t.unsqueeze(0)) for t in torch.tensor_split(x_ref.view(-1, HIDDEN), 4, dim = 0)]
    out_ref = torch.cat(tiles, dim = 1).view_as(x)
    out_ref.backward(grad_out)

    torch.manual_seed(3)
    x_copy = x.clone().requires_grad_(True)
    out_copy = copied(x_copy)
    out_copy.backward(grad_out)

    torch.testing.assert_close(out_copy, out_ref)
    torch.testing.assert_close(x_copy.grad, x_ref.grad)
    for (name, p_ref), (_, p_copy) in zip(reference.named_parameters(), copied.named_parameters()):
        torch.testing.assert_close(p_copy.grad, p_ref.grad, msg = name)
pass
