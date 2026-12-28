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

"""Weights that are rebuilt after a load (MXFP4 blocks and scales into one stack) and layers that go to disk while loading."""

import pytest
import torch
import torch.nn as nn

import unsloth_zoo.block_swap as block_swap
import unsloth_zoo.block_swap_disk as disk
from unsloth_zoo.mxfp4_dequant import Mxfp4ExpertParam
from unsloth_zoo.mxfp4_stacked_experts import Mxfp4StackedExperts

pytestmark = pytest.mark.skipif(disk.disk_tier_reason() is not None, reason = "no disk tier here")

STACKS = ("gate_up", "down")


class Layer(nn.Module):

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(64, 64, bias = False)
        self.experts = Mxfp4StackedExperts(4, 64, 96, nn.SiLU(), False, device = "cpu")
        self.last = nn.Linear(64, 64, bias = False)


class Model(nn.Module):

    def __init__(self, layers = 3):
        super().__init__()
        self.layers = nn.ModuleList(Layer() for _ in range(layers))


@pytest.fixture
def load(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK_DIR", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", "1KB")
    monkeypatch.setattr(block_swap, "_host_memory", lambda: (64 << 30, 48 << 30))
    disk._SPILL[:] = []
    torch.manual_seed(0)
    model = Model()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dtype == torch.uint8:
                p.copy_(torch.randint(1, 250, p.shape, dtype = torch.uint8))
    raw = {n: p.detach().clone() for n, p in model.named_parameters()}
    state = block_swap._HostLoad(range(len(model.layers)), "spread")
    state.bind(model)
    yield model, state, raw
    disk._SPILL[:] = []


def _stored(p):
    ref = disk.disk_ref(p)
    assert ref is not None, "this weight lost its place on disk"
    data, _owner = disk.read_bytes(ref.store, ref.offset, ref.nbytes)
    return data.view(ref.dtype).view(ref.shape).clone()


def test_an_mxfp4_stack_is_whole_before_its_layer_goes_to_disk(load):
    model, state, raw = load
    for i in state.indices:
        state.evict(i)
    assert state.disk == set(state.indices)
    for i, layer in enumerate(model.layers):
        # What the loader calls once the model is loaded.
        layer.experts.finalize_packed()
        layer.experts.finalize()
        for name in STACKS:
            stack = getattr(layer.experts, f"{name}_proj")
            assert isinstance(stack, Mxfp4ExpertParam)
            assert torch.equal(_stored(stack), raw[f"layers.{i}.experts.{name}_blocks"])
            assert torch.equal(stack.mxfp4_scales, raw[f"layers.{i}.experts.{name}_scales"])
        for name in ("proj", "last"):
            assert torch.equal(_stored(getattr(layer, name).weight), raw[f"layers.{i}.{name}.weight"])


def test_the_layer_is_read_from_where_it_was_written(load):
    """Offsets that differ from the slot layout make BlockSwap write the whole layer a second time."""
    model, state, _ = load
    state.evict(0)
    params = [p for _, p in block_swap._swappable(model.layers[0])]
    layout, _ = block_swap._slot_layout(params, [torch.device("cpu")] * len(params))
    assert len({disk.disk_ref(p).offset - at for p, at in zip(params, layout)}) == 1


def test_a_registered_step_still_sees_the_weights(load):
    model, state, raw = load
    seen = []

    def double(layer):
        seen.append(layer)
        layer.proj.weight.data.mul_(2)

    model._unsloth_before_spill = {"double": double}
    state.evict(1)
    assert seen == [model.layers[1]]
    assert torch.equal(_stored(model.layers[1].proj.weight), raw["layers.1.proj.weight"] * 2)


def test_a_layer_kept_in_ram_is_left_to_the_loader(load, monkeypatch):
    model, state, raw = load
    monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", "1GB")
    model._unsloth_before_spill = {"fail": lambda layer: pytest.fail("the weights are in RAM")}
    state.evict(0)
    assert not state.disk and "gate_up_blocks" in model.layers[0].experts._parameters
