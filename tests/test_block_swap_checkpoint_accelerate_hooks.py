# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch
import torch.nn as nn

from unsloth_zoo import block_swap as bs

modeling_layers = pytest.importorskip("transformers.modeling_layers")
hooks = pytest.importorskip("accelerate.hooks")


def _layer():
    code = getattr(modeling_layers.GradientCheckpointingLayer.__init_subclass__, "__code__", None)
    if code is None or "forward_with_checkpointing" not in str(code.co_consts):
        pytest.skip(reason = "transformers < 5.23 checkpoints in __call__, so no forward wrapper to find")

    class Layer(modeling_layers.GradientCheckpointingLayer):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def forward(self, hidden_states):
            return self.proj(hidden_states)

    layer = Layer()
    layer.gradient_checkpointing = True
    layer._gradient_checkpointing_func = lambda fn, *a: fn(*a)
    layer.train()
    return layer


def test_plain_layer_checkpoints_in_forward():
    assert bs._checkpoints_in_forward(_layer())


def test_accelerate_dispatched_layer_checkpoints_in_forward():
    plain, layer = _layer(), _layer()
    hooks.add_hook_to_module(layer, hooks.ModelHook())
    assert "forward" in layer.__dict__
    assert bs._checkpoints_in_forward(layer)
    with torch.no_grad():
        # Grad off: 5.24+ reports no checkpoint but 5.23 does, so compare with plain.
        assert bs._checkpoints_in_forward(layer) == bs._checkpoints_in_forward(plain)


def test_unrelated_forward_is_not_a_checkpoint():
    layer = nn.Linear(4, 4)
    layer.gradient_checkpointing = True
    layer.train()
    hooks.add_hook_to_module(layer, hooks.ModelHook())
    assert not bs._checkpoints_in_forward(layer)
