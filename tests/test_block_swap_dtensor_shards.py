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

"""Block swap on tensor parallel weights: a DTensor's local shard is what moves. The card is emulated (CPU)."""

from unittest.mock import patch

import pytest
import torch

from unsloth_zoo import block_swap as mod

_CARD = torch.device("cuda:0")


class _Event:
    def synchronize(self):
        pass


@pytest.fixture
def layer(tmp_path):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Shard, distribute_tensor

    dist.init_process_group("gloo", init_method = f"file://{tmp_path / 'store'}", rank = 0, world_size = 1)
    try:
        linear = torch.nn.Linear(3, 2, bias = False).requires_grad_(False)
        whole = distribute_tensor(torch.arange(6.0).view(2, 3), init_device_mesh("cpu", (1,)), [Shard(0)])
        linear.weight = torch.nn.Parameter(whole, requires_grad = False)
        yield linear
    finally:
        dist.destroy_process_group()


def _swap(layer):
    sw = mod.BlockSwap.__new__(mod.BlockSwap)
    sw.depth, sw.streams, sw.handles = 1, {_CARD: object()}, []
    empty = torch.empty

    def on_cpu(*args, **kwargs):
        if torch.device(kwargs.get("device", "cpu")).type == "cuda":
            kwargs["device"] = "cpu"
        return empty(*args, **kwargs)

    with patch.object(torch.cuda, "Event", return_value = _Event()), patch.object(torch, "empty", on_cpu):
        b = mod._Block(layer, sw.streams, _CARD)
    sw.blocks, sw.indices = [b], [0]
    b.pack({_CARD: torch.empty(b.nbytes(), dtype = torch.uint8)})
    b.evict()
    sw._hook_state(0, layer)
    return sw, b


def test_the_local_shard_moves_and_the_dtensor_stays(layer):
    whole = layer.weight
    sw, b = _swap(layer)
    assert layer.weight is whole and whole.shape == (2, 3)
    assert b.params[0] is whole._local_tensor and whole._local_tensor.numel() == 0
    assert b.where == [(layer, "weight", 0)] and torch.equal(b.host[0], torch.arange(6.0).view(2, 3))
    sw._rekey(b)  # the same weight is no replacement


def test_state_dict_and_load_go_through_the_host_copy(layer):
    from torch.distributed.tensor import DTensor

    sw, b = _swap(layer)
    saved = layer.state_dict()["weight"]
    assert isinstance(saved, DTensor) and torch.equal(saved.full_tensor(), torch.arange(6.0).view(2, 3))
    saved = {"weight": DTensor(saved._local_tensor + 1, saved._spec, requires_grad = False)}
    layer.load_state_dict(saved)
    assert torch.equal(b.host[0], torch.arange(1.0, 7.0).view(2, 3)) and layer.weight._local_tensor.numel() == 0


def test_swapped_blocks_are_found_by_the_dtensor(layer):
    sw, b = _swap(layer)
    mod._LIVE_SWAPS.add(sw)
    try:
        assert mod._swapped_blocks_of([layer.weight]) == [(sw, b)]
    finally:
        mod._LIVE_SWAPS.discard(sw)
