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

"""A packed GGUF model keeps its frozen linears as uint8 blocks: a 16-bit save writes out * in elements each."""

import torch
from torch import nn

from unsloth_zoo.disk_utils import logical_numel, model_16bit_bytes, model_logical_numel

_OUT, _IN, _ROW_BYTES = 64, 256, 144  # one Q4_K block (256 values) per row is 144 bytes


class _PackedLinear(nn.Module):
    """Stands in for a packed GGUF linear: `weight_packed` holds the blocks, the shape lives on the module."""

    def __init__(self):
        super().__init__()
        self.in_features, self.out_features = _IN, _OUT
        self.weight_packed = nn.Parameter(torch.zeros(_OUT, _ROW_BYTES, dtype = torch.uint8), requires_grad = False)
        self.bias = nn.Parameter(torch.zeros(_OUT, dtype = torch.bfloat16), requires_grad = False)


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(32, _IN, dtype = torch.bfloat16)
        self.q_proj = _PackedLinear()
        self.lm_head = _PackedLinear()
        experts = nn.Parameter(torch.zeros(2 * _OUT, _ROW_BYTES, dtype = torch.uint8), requires_grad = False)
        experts._original_shape = torch.Size((2, _OUT, _IN))
        self.experts = experts


def test_packed_gguf_weights_count_their_logical_elements():
    model = _Model()
    want = 32 * _IN + 2 * (_OUT * _IN + _OUT) + 2 * _OUT * _IN
    assert model_logical_numel(model) == want
    assert model_16bit_bytes(model) == 2 * want


def test_a_packed_expert_stack_counts_its_original_shape():
    assert logical_numel(_Model().experts) == 2 * _OUT * _IN


def test_plain_uint8_and_bf16_parameters_are_unchanged():
    plain = nn.Linear(_IN, _OUT, dtype = torch.bfloat16)
    assert model_logical_numel(plain) == _OUT * _IN + _OUT
