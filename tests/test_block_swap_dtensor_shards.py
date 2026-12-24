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


def test_moving_the_model_keeps_the_swapped_shard(layer):
    # Trainer.train() calls model.to(device): a DTensor then gets a new local tensor.
    layer.other = torch.nn.Linear(3, 2, bias = False)
    model = torch.nn.Sequential(layer)
    sw, b = _swap(layer)
    local = layer.weight._local_tensor
    model.to("cpu")
    assert layer.weight._local_tensor is local is b.params[0]
    sw._rekey(b)
    assert torch.equal(model.state_dict()["0.weight"].full_tensor(), torch.arange(6.0).view(2, 3))
    model.to(torch.float64)
    weight = layer.weight
    assert weight._local_tensor is local and layer.other.weight.dtype == torch.float64
    assert weight.dtype == weight._spec.tensor_meta.dtype == local.dtype == torch.float32
    assert model.state_dict()["0.weight"]._spec.tensor_meta.dtype == torch.float32
    del layer.other
    model.to("meta")
    assert layer.weight._local_tensor is local and layer.weight.device == local.device
    assert torch.equal(model.state_dict()["0.weight"].full_tensor(), torch.arange(6.0).view(2, 3))
    for handle in sw.handles:
        handle.remove()
    model.to("cpu")
    assert layer.weight._local_tensor is not local and "_apply" not in layer.__dict__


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


def test_a_replaced_dtensor_reaches_every_alias_and_a_trainable_one_is_refused(layer):
    from torch.distributed.tensor import DTensor

    layer.tied = torch.nn.Linear(3, 2, bias = False)
    layer.tied.weight = layer.weight
    sw, b = _swap(layer)
    spec = layer.weight._spec
    new = torch.nn.Parameter(DTensor(torch.full((2, 3), 7.0), spec, requires_grad = False), requires_grad = False)
    layer.weight = new
    sw._rekey(b)
    assert layer.tied.weight is new and torch.equal(b.host[0], torch.full((2, 3), 7.0))
    sw._rekey(b)
    layer.weight = torch.nn.Parameter(DTensor(torch.ones(2, 3), spec, requires_grad = False))
    with pytest.raises(ValueError, match = "trainable"):
        sw._rekey(b)


def test_a_dtensor_saved_under_another_key_gets_the_host_copy(layer):
    sw, b = _swap(layer)
    state = {"renamed": layer.weight.data}
    sw._state_dict(0)(layer, state, "", {})
    assert torch.equal(state["renamed"].full_tensor(), torch.arange(6.0).view(2, 3))


def test_a_deferred_stand_in_has_the_whole_shape(layer):
    from torch.distributed.tensor import DTensor, Shard

    whole = DTensor(
        layer.weight._local_tensor,
        type(layer.weight._spec)(layer.weight._spec.mesh, (Shard(0),), tensor_meta = type(
            layer.weight._spec.tensor_meta)(torch.Size([4, 3]), (3, 1), torch.float32)),
        requires_grad = False)
    layer.weight = torch.nn.Parameter(whole, requires_grad = False)
    sw, b = _swap(layer)
    b.disk = object()
    try:
        with mod.deferred_swapped_state_dict():
            assert layer.state_dict()["weight"].shape == (4, 3)
    finally:
        b.disk = None


def _load_with_other_placements(rank, store):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.tensor import Replicate, Shard, distribute_tensor

    dist.init_process_group("gloo", init_method = f"file://{store}", rank = rank, world_size = 2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        layer = torch.nn.Linear(4, 4, bias = False)
        layer.weight = torch.nn.Parameter(distribute_tensor(torch.zeros(4, 4), mesh, [Shard(0)]), requires_grad = False)
        sw, b = _swap(layer)
        for k, placement in enumerate((Replicate(), Shard(1), Shard(0))):
            value = torch.arange(16.0).view(4, 4) + k
            layer.load_state_dict({"weight": distribute_tensor(value, mesh, [placement])})
            assert torch.equal(b.host[0], value.chunk(2)[rank])
        with pytest.raises(RuntimeError, match = "size mismatch"):
            layer.load_state_dict({"weight": distribute_tensor(torch.zeros(3, 4), mesh, [Shard(0)])})
    finally:
        dist.destroy_process_group()


def test_a_checkpoint_with_other_placements_is_redistributed(tmp_path):
    torch.multiprocessing.spawn(_load_with_other_placements, args = (str(tmp_path / "store"),), nprocs = 2)
