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

"""CPU full finetuning of bfloat16 weights: the embedding gradient of a token seen many times in a batch is its float32
sum, rounded once. torch adds it up in bfloat16, which stops growing."""

import copy

import pytest
import torch

from unsloth_zoo.cpu import ops

VOCAB, WIDTH = 64, 16


def _embedding(padding_idx = None):
    torch.manual_seed(0)
    return torch.nn.Embedding(VOCAB, WIDTH, padding_idx = padding_idx).to(torch.bfloat16)


def _gradient(module, ids, share):
    """`share` of every row's gradient is common to its token, as the updates of a frequent token are."""
    torch.manual_seed(1)
    common = torch.randn(VOCAB, WIDTH)[ids]
    grad = (share * common + (1 - share) * torch.randn(*ids.shape, WIDTH)).to(torch.bfloat16) * 1e-3
    module.weight.grad = None
    module(ids).backward(grad)
    want = torch.zeros(VOCAB, WIDTH).index_add_(0, ids.reshape(-1), grad.float().reshape(-1, WIDTH))
    if module.padding_idx is not None:
        want[module.padding_idx] = 0
    return module.weight.grad, want


@pytest.mark.parametrize("padding_idx", [None, 3])
def test_repeated_tokens_keep_their_whole_gradient(padding_idx):
    ids = torch.randint(0, 8, (4, 4096), generator = torch.Generator().manual_seed(0))
    plain, want = _gradient(_embedding(padding_idx), ids, 0.5)
    assert (plain.float() - want).norm() > 0.1 * want.norm(), "torch sums correctly now: this patch can go"
    module = _embedding(padding_idx)
    ops.sum_embedding_gradients_in_float32(torch.nn.Sequential(module))
    got, want = _gradient(module, ids, 0.5)
    assert got.dtype == torch.bfloat16 and torch.equal(got, want.to(torch.bfloat16))


def test_output_and_other_uses_are_unchanged():
    module, patched = _embedding(), _embedding()
    ops.sum_embedding_gradients_in_float32(patched)
    ids = torch.arange(10)
    assert torch.equal(module(ids), patched(ids))
    assert set(module.state_dict()) == set(patched.state_dict())
    twin = copy.deepcopy(patched)  # bound to its own weight, not to the original's
    twin.weight.data.zero_()
    assert not twin(ids).any() and patched(ids).any()
    # A float32 weight takes torch's own path.
    wide = _embedding().float()
    ops.sum_embedding_gradients_in_float32(wide)
    assert type(wide(ids).grad_fn).__name__ == "EmbeddingBackward0"


def test_a_scaled_or_replaced_embedding_is_left_alone():
    class Scaled(torch.nn.Embedding):
        def forward(self, ids):
            return super().forward(ids) * 2

    scaled = Scaled(VOCAB, WIDTH)
    ops.sum_embedding_gradients_in_float32(scaled)
    assert "forward" not in vars(scaled)
