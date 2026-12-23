# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""A compiled class only calls `<Class>_forward`, where the layer loop is: the hook must still find the tower."""

import functools

import pytest
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from unsloth_zoo.peft_utils import requires_grad_for_gradient_checkpointing


def _undecorated(function):
    return function


def _decorated(function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        return function(*args, **kwargs)
    return wrapper


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 8, bias = False)

    def forward(self, hidden_states):
        return hidden_states + self.proj(hidden_states)


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Block() for _ in range(2)])


@_undecorated
def PlainEncoder_forward(self, inputs_embeds):
    hidden_states = inputs_embeds
    for encoder_layer in self.layers[: len(self.layers)]:
        hidden_states = checkpoint(encoder_layer, hidden_states, use_reentrant = True)
    return hidden_states


@_decorated
def DecoratedEncoder_forward(self, inputs_embeds):
    hidden_states = inputs_embeds
    for encoder_layer in self.layers[: len(self.layers)]:
        hidden_states = checkpoint(encoder_layer, hidden_states, use_reentrant = True)
    return hidden_states


class PlainEncoder(_Encoder):
    def forward(self, inputs_embeds):
        return PlainEncoder_forward(self, inputs_embeds = inputs_embeds)


class DecoratedEncoder(_Encoder):
    def forward(self, inputs_embeds):
        return DecoratedEncoder_forward(self, inputs_embeds = inputs_embeds)


class InheritingEncoder(PlainEncoder):
    pass


class _Tower(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.patch_embedder = nn.Linear(8, 8, bias = False)
        self.encoder = encoder()

    def forward(self, pixel_values):
        return _Tower_forward(self, pixel_values = pixel_values)


def _Tower_forward(self, pixel_values):
    return self.encoder(inputs_embeds = self.patch_embedder(pixel_values))


class _Composite(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.vision_tower = _Tower(encoder)
        self.head = nn.Linear(8, 8, bias = False)

    def get_image_features(self, pixel_values):
        return self.vision_tower(pixel_values)

    def forward(self, pixel_values):
        return self.head(self.get_image_features(pixel_values))


def _device_map_hooks(model):
    hooks = pytest.importorskip("accelerate.hooks")
    for module in list(model.modules()):
        hooks.add_hook_to_module(module, hooks.AlignDevicesHook(io_same_device = True))


@pytest.mark.parametrize("dispatched", [False, True])
@pytest.mark.parametrize("encoder", [PlainEncoder, DecoratedEncoder, InheritingEncoder])
def test_every_block_of_a_compiled_tower_gets_a_gradient(encoder, dispatched):
    torch.manual_seed(0)
    model = _Composite(encoder)
    if dispatched: _device_map_hooks(model)
    model.vision_tower.patch_embedder.weight.requires_grad_(False)
    requires_grad_for_gradient_checkpointing(model)
    model(torch.randn(2, 8)).sum().backward()
    for block in model.vision_tower.encoder.layers:
        assert block.proj.weight.grad is not None and block.proj.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("encoder", [PlainEncoder, DecoratedEncoder])
def test_a_frozen_compiled_tower_is_left_alone(encoder):
    model = _Composite(encoder)
    model.vision_tower.requires_grad_(False)
    requires_grad_for_gradient_checkpointing(model)
    seen = []
    model.vision_tower.encoder.layers[0].register_forward_pre_hook(lambda module, args: seen.append(args[0].requires_grad))
    with pytest.warns(UserWarning):
        model(torch.randn(2, 8)).sum().backward()
    assert seen == [False]
