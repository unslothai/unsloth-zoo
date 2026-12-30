# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Unsloth's fused LoRA MLP skips the replay down projection only for this module, so wrappers must resolve to None."""

import functools

import pytest
import torch

from unsloth_zoo import gradient_checkpointing as gc


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 4)
        self.seen = []

    def forward(self, x, scale = 1.0):
        self.seen.append(gc.gradient_checkpoint_replay_module())
        return self.linear(x) * scale

    def helper(self, x):
        return self.forward(x) + 1


def _wrapped(forward):
    @functools.wraps(forward)
    def forward_with_checkpointing(self, *args, **kwargs):
        return forward(self, *args, **kwargs)

    return forward_with_checkpointing


def test_resolves_whole_module_calls_only():
    layer = _Layer()
    resolve = gc._replayed_module
    assert resolve(layer) is layer
    assert resolve(layer.__call__) is layer
    assert resolve(layer.forward) is layer
    assert resolve(functools.partial(torch.nn.Module.__call__.__get__(layer), scale = 2.0)) is layer
    assert resolve(functools.partial(type(layer).forward, layer, scale = 2.0)) is layer
    assert resolve(gc._KeywordArgumentCall(functools.partial(layer.__call__), ("scale",), {})) is layer

    def custom_forward(*inputs):
        return layer(*inputs)

    assert resolve(custom_forward) is None
    custom_forward._unsloth_checkpoint_module = layer
    assert resolve(custom_forward) is layer
    assert resolve(layer.helper) is None
    assert resolve(functools.partial(layer.helper)) is None
    assert resolve(lambda x: layer(x) + 1) is None
    assert resolve(functools.partial(type(layer).forward, _Layer())) is not layer
    assert resolve(None) is None


def test_wrapped_class_forward_resolves(monkeypatch):
    # transformers >= 5.23 / Unsloth block compile wrap type(self).forward.
    inner = _Layer.forward
    monkeypatch.setattr(_Layer, "forward", _wrapped(inner))
    layer = _Layer()
    assert gc._replayed_module(functools.partial(inner, layer)) is layer


_SMART = pytest.param(
    "smart",
    marks = pytest.mark.skipif(not torch.cuda.is_available(), reason = "the offloading checkpointer needs CUDA"),
)


@pytest.mark.parametrize("kind", ["unsloth", "offloaded", _SMART])
def test_replay_module_set_only_during_replay(kind, monkeypatch):
    layer = _Layer()
    x = torch.randn(3, 4, requires_grad = True)
    function = functools.partial(torch.nn.Module.__call__.__get__(layer), scale = 2.0)
    if kind == "unsloth":
        out = gc.unsloth_gradient_checkpoint(function, x, use_reentrant = True)
    elif kind == "offloaded":
        out = gc.Unsloth_Offloaded_Gradient_Checkpointer.apply(function, x)
    else:
        gc.initialize_unsloth_gradient_checkpointing(torch.float32)
        x = x.detach().cuda().requires_grad_(True)
        layer.cuda()
        out = gc.UnslothCheckpointFunction.apply(function, False, x)
    assert layer.seen == [None]
    out.sum().backward()
    assert layer.seen == [None, layer]
    assert gc.gradient_checkpoint_replay_module() is None
    assert not gc.in_gradient_checkpoint_recompute()


def test_nested_marker_restores_function():
    layer = _Layer()
    with gc._gradient_checkpoint_recompute_marker(layer):
        assert gc.gradient_checkpoint_replay_module() is layer
        with gc._gradient_checkpoint_recompute_marker(None):
            assert gc.gradient_checkpoint_replay_module() is None
        assert gc.gradient_checkpoint_replay_module() is layer
    assert gc.gradient_checkpoint_replay_module() is None


def test_module_with_forward_hook_is_never_reported():
    layer = _Layer()
    handle = layer.register_forward_hook(lambda module, args, output: output.square())
    with gc._gradient_checkpoint_recompute_marker(layer):
        assert gc.gradient_checkpoint_replay_module() is None
    handle.remove()
    handle = torch.nn.modules.module.register_module_forward_hook(lambda module, args, output: None)
    try:
        with gc._gradient_checkpoint_recompute_marker(layer):
            assert gc.gradient_checkpoint_replay_module() is None
    finally:
        handle.remove()
    with gc._gradient_checkpoint_recompute_marker(layer):
        assert gc.gradient_checkpoint_replay_module() is layer


def test_module_with_overridden_call_is_never_reported():
    class _Squared(_Layer):
        def __call__(self, *args, **kwargs):
            return super().__call__(*args, **kwargs).square()

    layer = _Squared()
    assert gc._replayed_module(layer) is None
    assert gc._replayed_module(layer.__call__) is None
    assert gc._replayed_module(_Layer()) is not None


def _swap(layer):
    """A BlockSwap that only passes through: the hook and the closure around a checkpoint are the real ones."""
    from unsloth_zoo import block_swap as bs

    swap = bs.BlockSwap.__new__(bs.BlockSwap)
    swap._enter = lambda i, args, kwargs: None
    swap._leave = lambda i, module, output: output
    return swap


def test_an_offloaded_layer_is_still_the_whole_replay():
    layer = _Layer()
    layer.register_forward_hook(_swap(layer)._post(0))
    x = torch.randn(3, 4, requires_grad = True)
    gc.unsloth_gradient_checkpoint(layer.__call__, x, use_reentrant = True).sum().backward()
    assert layer.seen == [None, layer]


def test_a_checkpoint_inside_the_forward_of_an_offloaded_layer_resolves():
    layer = _Layer()
    layer._gradient_checkpointing_func = functools.partial(gc.unsloth_gradient_checkpoint, use_reentrant = True)
    assert _swap(layer)._wrap_checkpoint(layer, 0)
    x = torch.randn(3, 4, requires_grad = True)
    layer._gradient_checkpointing_func(functools.partial(type(layer).forward, layer), x).sum().backward()
    assert layer.seen == [None, layer]


@pytest.mark.parametrize("place", ["beside", "around"])
def test_an_observer_of_an_offloaded_layer_keeps_its_output(place):
    layer, seen = _Layer(), []
    hook = _swap(layer)._post(0)

    @functools.wraps(hook)   # copies the marks of the hook too
    def watch(module, args, output):
        seen.append(output)
        return hook(module, args, output) if place == "around" else None

    if place == "beside":
        layer.register_forward_hook(hook)
    layer.register_forward_hook(watch)
    x = torch.randn(3, 4, requires_grad = True)
    gc.unsloth_gradient_checkpoint(layer.__call__, x, use_reentrant = True).sum().backward()
    assert layer.seen == [None, None] and len(seen) == 2
