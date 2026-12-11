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

"""promote_host_to_vram / demote_host_promotions on CPU: the card is emulated, so these run without a GPU."""

import gc
import weakref
from unittest.mock import patch

import pytest
import torch

from unsloth_zoo import block_swap as mod

_CARD = torch.device("cuda:0")


class _Event:
    def synchronize(self):
        pass


def _card_on_cpu():
    empty = torch.empty

    def emulated(*args, **kwargs):
        if torch.device(kwargs.get("device", "cpu")).type == "cuda":
            kwargs["device"] = "cpu"
        return empty(*args, **kwargs)

    return patch.object(torch, "empty", emulated)


def _swap(inference_install):
    layer = torch.nn.Linear(2, 2, bias = False).requires_grad_(False)
    with torch.no_grad():
        layer.weight.fill_(1)
    with torch.inference_mode(inference_install), torch.no_grad():
        sw = mod.BlockSwap.__new__(mod.BlockSwap)
        sw.depth = 1
        sw.streams, sw.handles = {_CARD: object()}, []
        with patch.object(torch.cuda, "Event", return_value = _Event()), _card_on_cpu():
            b = mod._Block(layer, sw.streams, _CARD)
        sw.blocks, sw.indices = [b], [0]
        b.pack({_CARD: torch.empty(b.nbytes(), dtype = torch.uint8)})
        b.evict()
        sw._hook_state(0, layer)
    return layer, sw, b


def _promote(sw):
    with torch.inference_mode(), _card_on_cpu(), patch.object(torch.cuda, "synchronize"):
        assert sw.promote_host_to_vram({"cuda:0": 1 << 20})[0] == 1


def _demote(sw):
    with patch.object(torch.cuda, "synchronize"):
        return sw.demote_host_promotions()


def _load(layer, value):
    layer.load_state_dict({"weight": torch.full((2, 2), value)})
    assert torch.equal(layer.state_dict()["weight"], torch.full((2, 2), value))


@pytest.mark.parametrize("promote", [False, True])
def test_swap_installed_under_inference_mode_takes_every_load(promote):
    layer, sw, b = _swap(True)
    assert b.host[0].is_inference()
    if promote:
        _promote(sw)
        _load(layer, 2.0)
        assert _demote(sw)[0] == 1
    # After demotion the inference-mode host copy serves again, and a later load must still write it.
    _load(layer, 3.0)
    assert torch.equal(b.host[0], torch.full((2, 2), 3.0))


def test_failed_drain_keeps_the_promotions():
    _, sw, b = _swap(False)
    _promote(sw)
    with patch.object(torch.cuda, "synchronize", side_effect = RuntimeError("drain failed")):
        with pytest.raises(RuntimeError, match = "drain failed"):
            sw.demote_host_promotions()
    assert b.ram_copy is not None and b.host is not b.ram_copy[1]
    assert _demote(sw)[0] == 1 and b.ram_copy is None
    assert _demote(sw) == (0, 0)


@pytest.mark.parametrize("promote", [False, True])
def test_swap_installed_under_inference_mode_takes_a_rebound_weight(promote):
    layer, sw, b = _swap(True)
    if promote:
        _promote(sw)
        assert _demote(sw)[0] == 1
    layer._parameters["weight"] = torch.nn.Parameter(torch.full((2, 2), 7.0), requires_grad = False)
    sw._rekey(b)
    assert torch.equal(b.host[0], torch.full((2, 2), 7.0))
    _load(layer, 4.0)


@pytest.mark.parametrize("inference_install", [False, True])
def test_load_from_keep_vars_keeps_no_autograd_link(inference_install):
    # A grad-requiring source (state_dict(keep_vars = True)) must be copied, not linked into the host copy's graph.
    layer, sw, b = _swap(inference_install)
    for value in (2.0, 3.0):
        source = torch.nn.Linear(2, 2, bias = False)
        with torch.no_grad():
            source.weight.fill_(value)
        alive = weakref.ref(source.weight)
        layer.load_state_dict(source.state_dict(keep_vars = True))
        del source
        gc.collect()
        assert alive() is None
        assert not b.host[0].requires_grad and b.host[0].grad_fn is None
        assert torch.equal(b.host[0], torch.full((2, 2), value))


def test_concurrent_demotions_one_moves_the_other_is_a_no_op():
    _, sw, b = _swap(False)
    _promote(sw)
    results, entered = [], []

    def nested_demote(_dev):
        # A second caller enters while the first is draining.
        if not entered:
            entered.append(True)
            results.append(sw.demote_host_promotions())

    with patch.object(torch.cuda, "synchronize", side_effect = nested_demote):
        results.append(sw.demote_host_promotions())
    assert sorted(results) == [(0, 0), (1, 512)] and b.ram_copy is None
