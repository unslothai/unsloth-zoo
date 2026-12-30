# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""An adapter that reads its base weight while it is made gets the real weight of an offloaded layer."""

import functools
import os
import sys

import pytest
import torch
import torch.nn as nn

peft = pytest.importorskip("peft")
from peft.tuners.lora import dora
from peft.utils.other import ModulesToSaveWrapper

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_block_swap_changed_weights as swapped
from test_block_swap_changed_weights import _cpu_streams  # noqa: F401

D = swapped.D


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Linear(D, D, bias = False)
        self.norm = nn.LayerNorm(D, bias = False)
        nn.init.normal_(self.norm.weight)

    def forward(self, x):
        return self.norm(self.w(x))


class _Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Layer() for _ in range(5)])


def _unpatched(monkeypatch, cls, name):
    """PEFT's own method: an earlier test may have left the patch of another copy of block_swap on it."""
    method = getattr(cls, name)
    while getattr(method, "_unsloth_block_swap", False):
        method = method.__wrapped__
    monkeypatch.setattr(cls, name, method)


@pytest.fixture
def net(monkeypatch):
    _unpatched(monkeypatch, dora.DoraLinearLayer, "update_layer")
    _unpatched(monkeypatch, ModulesToSaveWrapper, "update")
    torch.manual_seed(3407)
    model = _Net().requires_grad_(False)
    real = {name: p.clone() for name, p in model.named_parameters()}
    sw = swapped._swap(model.layers)
    swapped._mod._LIVE_SWAPS.add(sw)
    getattr(swapped._mod, "_patch_peft_adapter_init", lambda: None)()
    # A slot holds other bytes until its copy has finished.
    late = {}
    for block in sw.blocks:
        if block.resident:
            late[id(block)] = [p.clone() for p in block.params]
            for p in block.params:
                p.data.fill_(7.0)
    original = swapped._mod._Block.wait

    def wait(block):
        for p, value in zip(block.params, late.pop(id(block), ())):
            p.data.copy_(value)
        original(block)

    monkeypatch.setattr(swapped._mod._Block, "wait", wait)
    assert late and len(late) < len(sw.blocks)
    yield model, real, sw
    swapped._mod._LIVE_SWAPS.discard(sw)


def _config(**options):
    return peft.LoraConfig(r = 2, target_modules = ["w"], **options)


@pytest.mark.parametrize("second", [False, True])
def test_dora_magnitudes_come_from_the_real_weights(net, second):
    model, real, sw = net
    resident = [block.resident for block in sw.blocks]
    if second:
        model = peft.get_peft_model(model, _config())
        model.add_adapter("next", _config(use_dora = True))
    else:
        model = peft.get_peft_model(model, _config(use_dora = True))
    for index, layer in enumerate(model.base_model.model.layers):
        magnitude = layer.w.lora_magnitude_vector["next" if second else "default"].weight
        torch.testing.assert_close(magnitude, real[f"layers.{index}.w.weight"].norm(dim = 1))
    assert [block.resident for block in sw.blocks] == resident


def test_a_saved_module_copies_the_real_weights(net):
    model, real, sw = net
    resident = [block.resident for block in sw.blocks]
    model = peft.get_peft_model(model, _config())
    model.add_adapter("next", _config(modules_to_save = ["norm"]))
    for index, layer in enumerate(model.base_model.model.layers):
        copy = layer.norm.modules_to_save["next"].weight
        assert torch.equal(copy, real[f"layers.{index}.norm.weight"])
    assert [block.resident for block in sw.blocks] == resident


def test_a_plain_lora_reads_no_offloaded_weight(net, monkeypatch):
    model, _, sw = net
    monkeypatch.setattr(sw, "_fetch", functools.partial(pytest.fail, "read a layer"), raising = False)
    model = peft.get_peft_model(model, _config())
    model.add_adapter("next", _config())


def test_a_wrapped_saved_module_copies_the_real_weights(monkeypatch):
    # The wrapper of an evicted weight still reports the full shape.
    torchao = pytest.importorskip("torchao.quantization")
    if not hasattr(torchao, "Float8Tensor"):
        pytest.skip("this torchao has no Float8Tensor")
    _unpatched(monkeypatch, ModulesToSaveWrapper, "update")
    layers = nn.ModuleList([_Layer() for _ in range(5)]).requires_grad_(False)
    for layer in layers:
        layer.w.weight = nn.Parameter(
            torchao.Float8Tensor.from_hp(layer.w.weight.data, granularity = torchao.PerRow()), requires_grad = False)
    real = [layer.w.weight.dequantize().clone() for layer in layers]
    sw = swapped._swap(layers)
    monkeypatch.setattr(swapped._mod, "_LIVE_SWAPS", {sw})
    getattr(swapped._mod, "_patch_peft_adapter_init", lambda: None)()
    for layer, value in zip(layers, real):
        copy = ModulesToSaveWrapper(layer.w, "default").modules_to_save["default"].weight
        assert torch.equal(copy.dequantize(), value)


@pytest.mark.parametrize("where", ["read", "init"])
def test_an_error_leaves_the_layer_where_it_was(net, monkeypatch, where):
    model, _, sw = net
    resident = [block.resident for block in sw.blocks]
    free = sum(map(len, sw.free.values()))
    late = next(block for block in sw.blocks if not block.resident)
    wait = swapped._mod._Block.wait

    def broken(self, *args, **kwargs):
        if where == "read" and self is not late:
            return wait(self)
        if where == "init" and not late.resident:
            return norm(self, *args, **kwargs)
        raise RuntimeError("broken")

    norm = dora.DoraLinearLayer.get_weight_norm
    owner, name = (swapped._mod._Block, "wait") if where == "read" else (dora.DoraLinearLayer, "get_weight_norm")
    monkeypatch.setattr(owner, name, broken)
    with pytest.raises(RuntimeError, match = "broken"):
        peft.get_peft_model(model, _config(use_dora = True))
    assert [block.resident for block in sw.blocks] == resident
    assert sum(map(len, sw.free.values())) == free
