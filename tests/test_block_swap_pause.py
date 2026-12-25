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
"""BlockSwap.pause / resume / discard, on the CPU with a stand-in for torch.cuda's streams, or on the card."""

import contextlib
import functools
import importlib.util
import os

import pytest
import torch
import torch.nn as nn
import torch.utils.checkpoint as cp

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "block_swap_pause_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
BlockSwap = _mod.BlockSwap
DIM, LAYERS = 32, 8


class _Anything:
    def __init__(self, *args, **kwargs):
        pass

    def query(self):
        return True

    def elapsed_time(self, other):
        return 0.0

    def __getattr__(self, name):
        return lambda *a, **k: None


@pytest.fixture
def device(monkeypatch):
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setenv("UNSLOTH_DISABLE_PINNED_MEMORY", "1")
    for name in ("Stream", "Event", "current_stream", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, _Anything)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a: 0)
    return torch.device("cpu")


class _Layer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.base = nn.Linear(dim, dim, bias = False).requires_grad_(False)
        self.down = nn.Linear(dim, dim, bias = False).requires_grad_(False)
        self.lora = nn.Linear(dim, dim, bias = False)

    def forward(self, x):
        return x + torch.tanh(self.down(self.base(x))) + self.lora(x)


class _InsideLayer(_Layer):
    """Checkpoints inside its forward, as transformers' GradientCheckpointingLayer does."""
    gradient_checkpointing = True

    def __init__(self, dim):
        super().__init__(dim)
        self._gradient_checkpointing_func = functools.partial(cp.checkpoint, use_reentrant = False)

    def forward_with_checkpointing(self, x):
        return self._gradient_checkpointing_func(super().forward, x)

    forward = forward_with_checkpointing


def _layers(device, kind = _Layer):
    torch.manual_seed(0)
    return nn.ModuleList([kind(DIM) for _ in range(LAYERS)]).to(device)


def _step(layers, device):
    torch.manual_seed(1)
    x = torch.randn(4, DIM, device = device, requires_grad = True)
    for layer in layers:
        layer.lora.weight.grad = None
    h = x
    for layer in layers:
        h = layer(h) if isinstance(layer, _InsideLayer) else cp.checkpoint(layer, h, use_reentrant = False)
    h.square().sum().backward()
    return [h.detach().clone(), x.grad.clone()] + [layer.lora.weight.grad.clone() for layer in layers]


def _same(a, b):
    return all(torch.equal(x, y) for x, y in zip(a, b))


@pytest.mark.parametrize("kind", [_Layer, _InsideLayer])
@pytest.mark.parametrize("depth", [1, 2, "auto"])
def test_other_weights_run_while_a_swap_is_paused(device, depth, kind):
    layers = _layers(device, kind)
    want = _step(layers, device)
    swap = BlockSwap(layers, [1, 3, 5, 7], prefetch_depth = depth, device = device)
    assert _same(want, _step(layers, device))
    host = [b.host_buf[device].data_ptr() for b in swap.blocks]
    assert swap.pause() and not swap.handles and not swap.free
    kept = swap.host_weights()
    assert len(kept) == 8 and all(p.numel() == 0 and h.numel() > 0 for _, _, p, h in kept)
    # A second swap streams other weights (each one doubled) through the same layers.
    params = [(m, n, m._parameters[n]) for m, n, *_ in kept]
    for m, n, _, h in kept:
        m._parameters[n] = nn.Parameter(h.clone().mul_(2), requires_grad = False)
    whole = BlockSwap(layers, [1, 3, 5, 7], prefetch_depth = depth, device = device)
    double = _layers(device, kind)
    with torch.no_grad():
        for i in (1, 3, 5, 7):
            double[i].base.weight.mul_(2)
            double[i].down.weight.mul_(2)
    assert _same(_step(double, device), _step(layers, device))
    whole.discard()
    assert not whole.blocks and all(m._parameters[n].numel() == 0 for m, n, *_ in kept)
    for m, n, p in params:
        m._parameters[n] = p
    swap.resume(layers)
    assert [b.host_buf[device].data_ptr() for b in swap.blocks] == host
    for _ in range(2):
        assert _same(want, _step(layers, device))
    swap.remove()
    assert _same(want, _step(layers, device))
    assert not any(layer._forward_pre_hooks or layer._forward_hooks for layer in layers)


def test_a_swap_that_is_not_plain_host_ram_does_not_pause(device):
    layers = _layers(device)
    swap = BlockSwap(layers, [3, 7], prefetch_depth = 1, device = device)
    handles = list(swap.handles)
    swap._disk_tier = object()
    assert swap.pause() is False and swap.handles == handles
    swap._disk_tier = None
    swap.remove()
