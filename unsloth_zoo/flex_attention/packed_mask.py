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
"""Document-causal flex BlockMask for packed rows, built from position_ids without create_block_mask.

transformers builds the packed causal flex mask with create_block_mask(_compile = True), which evaluates the mask_mod
over every (q, kv) element: one Dynamo compile on the first batch (12-15 s on an L4 / A100), another past 2**31
elements (9-10 s at 64K), and a warm cost growing with the square of the length (36-50 ms at 64K). Documents are contiguous runs
of position_ids, so the tile layout follows from per-tile first / last document ids in a few small tensor ops, and the
element mask is an interval: kv in [first token of q's document, q]."""

import functools

import torch

__all__ = ["packed_causal_block_mask"]

try:
    from torch.nn.attention.flex_attention import _DEFAULT_SPARSE_BLOCK_SIZE as _BLOCK
except Exception:
    _BLOCK = 128


def _warm_device(cache, tensor, device):
    if device not in cache:
        cache[device] = tensor.to(device, non_blocking = True)


def packed_causal_block_mask(position_ids, block_size = _BLOCK):
    """BlockMask equal to transformers' flex create_causal_mask for packed position_ids [b, s] (no padding, no cache):
    causal within each document, where a document starts wherever position_ids does not grow by exactly 1."""
    from .sparse_blocks import tile_block_mask

    b, s = position_ids.shape
    device = position_ids.device
    n = -(-s // block_size)
    new_document = torch.diff(position_ids, prepend = position_ids[:, :1] - 1, dim = -1) != 1
    documents = new_document.cumsum(-1)
    starts = torch.where(new_document, torch.arange(s, device = device), 0).cummax(dim = 1)[0]

    # Documents never decrease, so a tile's first / last document are its first / last token's; the partial
    # last tile repeats its last document and is never whole.
    tail = n * block_size - s
    if tail:
        documents = torch.cat((documents, documents[:, -1:].expand(b, tail)), dim = -1)
    tiles = documents.view(b, n, block_size)
    low, high = tiles[..., 0], tiles[..., -1]
    whole = low == high
    if tail:
        whole[:, -1] = False
    rows = torch.arange(n, device = device)
    lower = rows[:, None] >= rows[None, :]
    # kv tile j <= q tile i is visible iff a document spans both (high[j] >= low[i] means high[j] == low[i]).
    visible = lower & (high[:, None, :] >= low[:, :, None])
    same = whole[:, :, None] & whole[:, None, :] & (low[:, :, None] == low[:, None, :])
    full = same & (rows[:, None] > rows[None, :])

    cache = {device: starts}

    def mask_mod(batch_idx, head_idx, q_idx, kv_idx):
        start = cache.get(getattr(q_idx, "device", device))
        if start is None:
            start = starts.to(q_idx.device, non_blocking = True)
            if not torch.compiler.is_compiling():
                cache[q_idx.device] = start
        return (kv_idx >= start[batch_idx, q_idx]) & (q_idx >= kv_idx)

    mask_mod._unsloth_mask_to_device = functools.partial(_warm_device, cache, starts)
    return tile_block_mask(visible.unsqueeze(1), full.unsqueeze(1), mask_mod, s, s, block_size = block_size)
