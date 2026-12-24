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

"""Gemma's MLP asks for the dtype of a projection; a packed GGUF / MXFP4 base must answer without decoding its matrix."""

import pytest
import torch
from torch import nn

from unsloth_zoo.temporary_patches.gemma import _linear_boundary_dtype, _to_boundary_dtype


class PackedLinear(nn.Module):
    """The packed base's surface: codes, a type, and a `weight` that decodes on every read."""

    decoded = 0

    def __init__(self, ggml_type, dtype=torch.bfloat16):
        super().__init__()
        self.weight_packed = nn.Parameter(torch.zeros(4, 8, dtype=torch.uint8), requires_grad=False)
        self.ggml_type, self.compute_dtype = ggml_type, dtype

    @property
    def weight(self):
        type(self).decoded += 1
        return self.weight_packed[:, :4].to(self.compute_dtype) * int(self.ggml_type)

    def forward(self, x):
        return x


class LoraLinear(nn.Module):
    """PEFT's layer: `weight` is a property that reads the base's."""

    def __init__(self, base):
        super().__init__()
        self.base_layer = base

    @property
    def weight(self):
        return self.base_layer.weight

    def forward(self, x):
        return self.base_layer(x)


class MLP(nn.Module):
    def __init__(self, gate_proj):
        super().__init__()
        self.gate_proj = gate_proj

    def forward(self, x):
        return self.gate_proj(_to_boundary_dtype(x, _linear_boundary_dtype(self, "gate_proj")))


@pytest.mark.parametrize("lora", (False, True))
@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16, torch.float32))
def test_packed_base_answers_without_a_decode(monkeypatch, dtype, lora):
    monkeypatch.setattr(PackedLinear, "decoded", 0)
    base = PackedLinear("12", dtype)
    mlp = MLP(LoraLinear(base) if lora else base)
    assert _linear_boundary_dtype(mlp, "gate_proj") == dtype
    assert PackedLinear.decoded == 0
    assert mlp(torch.ones(2, 4, dtype=torch.float32)).dtype == dtype


def test_layers_of_other_block_types_share_the_compiled_graph():
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm)
        return gm.forward

    torch._dynamo.reset()
    run = torch.compile(lambda mlp, x: mlp(x) * 2, backend=backend)
    try:
        for ggml_type in ("12", "13", "14"):
            run(MLP(LoraLinear(PackedLinear(ggml_type))), torch.ones(2, 4))
    finally:
        torch._dynamo.reset()
    assert len(graphs) == 1


def test_other_weights_are_read_as_before():
    assert _linear_boundary_dtype(MLP(nn.Linear(4, 4, dtype=torch.float16)), "gate_proj") == torch.float16
    assert _linear_boundary_dtype(MLP(LoraLinear(nn.Linear(4, 4))), "gate_proj") == torch.float32
    # Packed codes without a compute dtype (compressed-tensors): `weight` still answers.
    other = PackedLinear("12")
    other.compute_dtype = None
    other.__class__ = type("Compressed", (nn.Module,), {"weight": torch.zeros(1, dtype=torch.bfloat16)})
    assert _linear_boundary_dtype(MLP(other), "gate_proj") == torch.bfloat16
    # A bare Parameter, as Gemma 3's vision projector passes.
    holder = nn.Module()
    holder.projection = nn.Parameter(torch.zeros(2, dtype=torch.float16))
    assert _linear_boundary_dtype(holder, "projection") == torch.float16
