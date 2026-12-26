# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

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
    from .sparse_blocks import tile_block_mask

    b, s = position_ids.shape
    device = position_ids.device
    n = -(-s // block_size)
    new_document = torch.diff(position_ids, prepend = position_ids[:, :1] - 1, dim = -1) != 1
    documents = new_document.cumsum(-1)
    starts = torch.where(new_document, torch.arange(s, device = device), 0).cummax(dim = 1)[0]

    # Documents never decrease, so a tile's first/last tokens bound them; a padded tail is never whole.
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
    # Visible iff a document spans both tiles: high[j] >= low[i].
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
