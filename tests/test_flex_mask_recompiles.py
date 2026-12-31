# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Padded and unpadded flex masks keep one mask_mod structure; Gemma-3 recompiled per length."""

import pytest
import torch
from torch._dynamo.testing import CompileCounter

masking_utils = pytest.importorskip("transformers.masking_utils")
if "q_length" not in __import__("inspect").signature(masking_utils.flex_attention_mask).parameters:
    pytest.skip("transformers 4.x mask API: the patch is not installed", allow_module_level = True)


@pytest.fixture
def built(monkeypatch):
    from unsloth_zoo.temporary_patches import misc

    getattr(misc, "patch_flex_mask_keeps_padding_mask_mod", lambda: None)()
    mods = []
    monkeypatch.setattr(masking_utils, "create_block_mask", lambda mask_mod, **kw: mods.append(mask_mod))
    return mods


def _mask_mod(built, attention_mask, fn = None):
    L = attention_mask.shape[1]
    (fn or masking_utils.flex_attention_mask)(batch_size = 2, q_length = L, kv_length = L, attention_mask = attention_mask)
    return built.pop()


def _rows(lengths, L):
    return torch.stack([torch.arange(L) < n for n in lengths])


def _dense(mask_mod, L):
    q, kv = torch.arange(L)[:, None], torch.arange(L)[None, :]
    return torch.stack([mask_mod(torch.tensor(b), torch.tensor(0), q, kv) for b in range(2)])


def test_padded_and_unpadded_batches_share_one_graph(built):
    cc = CompileCounter()
    compiled = torch.compile(_dense, backend = cc, dynamic = None)
    torch._dynamo.reset()
    for lengths, L in (((6, 4), 6), ((9, 9), 9), ((7, 5), 7), ((11, 11), 11), ((8, 3), 8)):
        compiled(_mask_mod(built, _rows(lengths, L)), L)
    assert cc.frame_count <= 2, f"{cc.frame_count} graphs for 5 micro batches"


@pytest.mark.parametrize("lengths", [(6, 6), (6, 3)])
def test_mask_values_unchanged(built, lengths):
    rows = _rows(lengths, 6)
    ours = _dense(_mask_mod(built, rows), 6)
    stock = _dense(_mask_mod(built, rows, getattr(masking_utils.flex_attention_mask, "__wrapped__", None)), 6)
    assert torch.equal(ours, stock)
    with torch.no_grad():
        _mask_mod(built, rows)


@pytest.mark.parametrize("before", [0, 4])
@pytest.mark.parametrize("padded", [False, True])
@pytest.mark.parametrize("picture", [False, True])
def test_a_used_static_cache_keeps_the_prompt_causal(built, before, padded, picture):
    # The first full attention layer moves the cache's length counter before its attention reads the mask.
    from transformers import LlamaConfig, StaticCache

    config = LlamaConfig(hidden_size = 8, num_attention_heads = 2, num_key_value_heads = 2, num_hidden_layers = 1)
    cache = StaticCache(config = config, max_cache_len = 16)
    write = lambda n: cache.update(torch.zeros(2, 2, n, 4), torch.zeros(2, 2, n, 4), 0, {"cache_position": None})
    write(3)
    cache.reset()
    if before:
        write(before)
    rows = _rows((before + 6, before + 5), 16) if padded else None
    mask_function, blocks = masking_utils.causal_mask_function, torch.full((2, 16), -1)
    if picture:
        if not hasattr(masking_utils, "blockwise_overlay"):
            pytest.skip("no picture block masks in this transformers")
        blocks[:, before + 1 : before + 4] = 0
        mask_function = masking_utils.or_masks(mask_function, masking_utils.blockwise_overlay(blocks))
    masking_utils.flex_attention_mask(
        batch_size = 2, q_length = 6, kv_length = 16, q_offset = cache.get_seq_length(), attention_mask = rows,
        mask_function = mask_function,
    )
    mask_mod = built.pop()
    write(6)
    q, kv = torch.arange(6)[:, None], torch.arange(16)[None, :]
    seen = torch.stack([mask_mod(torch.tensor(b), torch.tensor(0), q, kv) for b in range(2)])
    inside = blocks[0] == 0
    want = ((kv <= q + before) | (inside[q + before] & inside[kv])).expand(2, -1, -1)
    assert torch.equal(seen, want & rows[:, None] if padded else want)


def test_older_torch_keeps_transformers_block_padding(monkeypatch):
    from unsloth_zoo.temporary_patches import misc

    original = masking_utils.flex_attention_mask
    stock = getattr(original, "__wrapped__", original)
    monkeypatch.setattr(masking_utils, "flex_attention_mask", stock)
    monkeypatch.setattr(torch, "__version__", "2.5.1+cu124")
    misc.patch_flex_mask_keeps_padding_mask_mod()
    assert masking_utils.flex_attention_mask is stock
