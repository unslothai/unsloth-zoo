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

import functools
import inspect
import os

import pytest
import torch
masking_utils = pytest.importorskip("transformers.masking_utils")

flex = pytest.importorskip("torch.nn.attention.flex_attention")

from unsloth_zoo.temporary_patches import misc  # noqa: E402
from unsloth_zoo.temporary_patches.misc import patch_transformers_masks  # noqa: E402
from unsloth_zoo.flex_attention.packed_mask import packed_causal_block_mask  # noqa: E402

if not misc._from_kv_blocks_takes_seq_lengths():
    pytest.skip("torch too old: BlockMask.from_kv_blocks has no seq_lengths, so the patch keeps transformers' builder", allow_module_level = True)


@pytest.fixture(scope = "module")
def patched():
    patch_transformers_masks()
    return masking_utils


@pytest.fixture(autouse = True)
def eager_block_mask(monkeypatch):
    original = flex.create_block_mask
    monkeypatch.setattr(masking_utils, "create_block_mask", lambda *a, **k: original(*a, **{**k, "_compile": False}))
    # The packed builder only engages while the registry holds masking_utils.flex_attention_mask; a file
    # sharing this xdist worker may have left another wrapper registered, so establish it here.
    monkeypatch.setitem(
        type(masking_utils.ALL_MASK_ATTENTION_FUNCTIONS)._global_mapping, "flex_attention", masking_utils.flex_attention_mask,
    )
    monkeypatch.delenv("UNSLOTH_FLEX_PACKED_MASK", raising = False)


def _declining_gates():
    registered = masking_utils.ALL_MASK_ATTENTION_FUNCTIONS["flex_attention"]
    return {
        "registry is masking_utils.flex_attention_mask": registered is masking_utils.flex_attention_mask,
        "create_causal_mask is Unsloth's wrapper": getattr(masking_utils.create_causal_mask, "__qualname__", "").endswith(
            "return_attention_mask"),
        "tracing": misc._is_tracing_masks(),
        "proxy tracing": misc._is_proxy_tracing(),
        "UNSLOTH_FLEX_PACKED_MASK": os.environ.get(misc._PACKED_FLEX_MASK_ENV),
    }


def _config(implementation = "flex_attention"):
    from transformers import AutoConfig
    config = AutoConfig.for_model("llama", num_hidden_layers = 1, hidden_size = 8, num_attention_heads = 2)
    config._attn_implementation = implementation
    return config


def _kwargs(position_ids, batch = None, **extra):
    params = inspect.signature(masking_utils._unsloth_original_create_causal_mask).parameters
    batch = batch or position_ids.shape[0]
    kwargs = {
        "inputs_embeds" if "inputs_embeds" in params else "input_embeds": torch.zeros(batch, position_ids.shape[1], 8),
        "attention_mask": None,
        "past_key_values": None,
        "position_ids": position_ids,
    }
    if "cache_position" in params:
        kwargs["cache_position"] = torch.arange(position_ids.shape[1])
    kwargs.update(extra)
    return kwargs


def _random_positions(batch, length, mean, generator, minimum = 1):
    rows = []
    for _ in range(batch):
        row = []
        while len(row) < length:
            size = int(torch.randint(minimum, 2 * mean, (1,), generator = generator))
            row.extend(range(min(size, length - len(row))))
        rows.append(row)
    return torch.tensor(rows)


def _assert_same(ours, reference, elementwise = True):
    assert isinstance(ours, flex.BlockMask)
    assert torch.equal(ours.to_dense(), reference.to_dense())
    assert torch.equal(ours.kv_num_blocks, reference.kv_num_blocks)
    assert torch.equal(ours.full_kv_num_blocks, reference.full_kv_num_blocks)
    assert torch.equal(ours.q_num_blocks, reference.q_num_blocks)
    for name in ("kv_num_blocks", "kv_indices", "full_kv_num_blocks", "full_kv_indices", "q_num_blocks", "q_indices",
                 "full_q_num_blocks", "full_q_indices"):
        assert getattr(ours, name).is_contiguous(), name
    assert torch.equal(ours.full_q_num_blocks, reference.full_q_num_blocks)
    # Whole tensors, not just the counted prefix: flex reads past the counts.
    for name in ("kv_indices", "full_kv_indices", "q_indices", "full_q_indices"):
        assert torch.equal(getattr(ours, name), getattr(reference, name)), name
    assert tuple(ours.seq_lengths) == tuple(reference.seq_lengths)
    if elementwise:
        b, s = ours.kv_num_blocks.shape[0], ours.seq_lengths[0]
        assert torch.equal(
            flex.create_mask(ours.mask_mod, b, 1, s, s, device = "cpu"),
            flex.create_mask(reference.mask_mod, b, 1, s, s, device = "cpu"),
        )


CASES = [
    torch.arange(300)[None],                                                    # one document, partial last tile
    torch.arange(256)[None],                                                    # one document, whole tiles
    torch.tensor([[0, 0, 0] + list(range(253))]),                               # 1-token documents
    torch.cat([torch.arange(128), torch.arange(128), torch.arange(77)])[None],  # documents on tile boundaries
    torch.cat([torch.arange(127), torch.arange(130), torch.arange(5)])[None],   # one short of / past a boundary
    torch.zeros(1, 200, dtype = torch.long),                                    # every token its own document
    torch.arange(5, 400)[None],                                                 # does not start at 0
]


@pytest.mark.parametrize("case", range(len(CASES)))
def test_builder_matches_transformers(patched, case):
    position_ids = CASES[case]
    reference = patched._unsloth_original_create_causal_mask(config = _config(), **_kwargs(position_ids))
    _assert_same(packed_causal_block_mask(position_ids), reference)


@pytest.mark.parametrize("case", [2, 3, 4, 5])
def test_patched_create_causal_mask_uses_it_for_packed_rows(patched, case):
    position_ids = CASES[case]
    before = misc.PACKED_FLEX_MASK_STATS["built"]
    ours = patched.create_causal_mask(config = _config(), **_kwargs(position_ids))
    assert misc.PACKED_FLEX_MASK_STATS["built"] == before + 1, f"packed builder declined: {_declining_gates()}"
    reference = patched._unsloth_original_create_causal_mask(config = _config(), **_kwargs(position_ids))
    _assert_same(ours, reference)


@pytest.mark.parametrize("shape", [(1, 1000, 40, 1), (3, 777, 100, 1), (2, 2049, 300, 50), (2, 1500, 5, 1)])
def test_random_packed_rows(patched, shape):
    generator = torch.Generator().manual_seed(sum(shape))
    position_ids = _random_positions(shape[0], shape[1], shape[2], generator, shape[3])
    ours = patched.create_causal_mask(config = _config(), **_kwargs(position_ids))
    reference = patched._unsloth_original_create_causal_mask(config = _config(), **_kwargs(position_ids))
    _assert_same(ours, reference)


def _sliced_create_block_mask(mask_mod, B, H, Q_LEN, KV_LEN, device = None, BLOCK_SIZE = 128, queries = 1024, **kwargs):
    # create_block_mask materializes int64 B x Q x KV intermediates: 5 GB for 2 x 16384 x 16384, too much beside
    # three xdist workers on a 16 GB runner. Its tile lists are per query tile, so build them a query slice at a time.
    parts = [
        flex.create_block_mask(lambda b, h, q, kv, start = start: mask_mod(b, h, q + start, kv), B, H,
                               min(queries, Q_LEN - start), KV_LEN, device = device, BLOCK_SIZE = BLOCK_SIZE)
        for start in range(0, Q_LEN, queries)
    ]
    lists = [torch.cat([getattr(p, name) for p in parts], 2)
             for name in ("kv_num_blocks", "kv_indices", "full_kv_num_blocks", "full_kv_indices")]
    return flex.BlockMask.from_kv_blocks(*lists, BLOCK_SIZE = BLOCK_SIZE, mask_mod = mask_mod, seq_lengths = (Q_LEN, KV_LEN))


def test_long_row_tiles(patched, monkeypatch):
    monkeypatch.setattr(masking_utils, "create_block_mask", _sliced_create_block_mask)
    position_ids = _random_positions(2, 16384, 200, torch.Generator().manual_seed(0))
    reference = patched._unsloth_original_create_causal_mask(config = _config(), **_kwargs(position_ids))
    _assert_same(packed_causal_block_mask(position_ids), reference, elementwise = False)


def test_unexpanded_position_ids(patched):
    position_ids = torch.cat([torch.arange(100), torch.arange(60)])[None]
    ours = patched.create_causal_mask(config = _config(), **_kwargs(position_ids, batch = 3))
    reference = patched._unsloth_original_create_causal_mask(config = _config(), **_kwargs(position_ids, batch = 3))
    assert ours.kv_num_blocks.shape[0] == 3
    _assert_same(ours, reference)


def test_declines_keep_transformers_builder(patched, monkeypatch):
    position_ids = torch.cat([torch.arange(100), torch.arange(60)])[None]
    before = misc.PACKED_FLEX_MASK_STATS["built"]
    seen = []
    eager = masking_utils.create_block_mask
    def spy(*a, **k):
        seen.append(1)
        try:
            return eager(*a, **k)
        except IndexError:   # some versions index the packed ids past the end with a query offset
            return None
    monkeypatch.setattr(masking_utils, "create_block_mask", spy)
    patched.create_causal_mask(config = _config(), **_kwargs(position_ids, attention_mask = torch.ones(1, 160, dtype = torch.long)))
    patched.create_causal_mask(config = _config(), **_kwargs(position_ids, and_mask_function = lambda b, h, q, k: q >= 0))
    if "cache_position" in inspect.signature(masking_utils._unsloth_original_create_causal_mask).parameters:
        patched.create_causal_mask(config = _config(), **_kwargs(position_ids, cache_position = torch.arange(1, 161)))
        expected = 4
    else:
        expected = 3
    monkeypatch.setenv("UNSLOTH_FLEX_PACKED_MASK", "0")
    patched.create_causal_mask(config = _config(), **_kwargs(position_ids))
    assert misc.PACKED_FLEX_MASK_STATS["built"] == before
    assert len(seen) == expected


def test_other_implementations_untouched(patched):
    position_ids = torch.cat([torch.arange(100), torch.arange(60)])[None]
    before = misc.PACKED_FLEX_MASK_STATS["built"]
    mask = patched.create_causal_mask(config = _config("sdpa"), **_kwargs(position_ids))
    assert not isinstance(mask, flex.BlockMask)
    assert misc.PACKED_FLEX_MASK_STATS["built"] == before


def test_tile_block_mask_narrow_grid_keeps_from_kv_blocks_q_lists(monkeypatch):
    from torch.nn.attention.flex_attention import BlockMask
    from unsloth_zoo.flex_attention.sparse_blocks import _pack_ascending, tile_block_mask
    visible = torch.ones(1, 1, 3, 2, dtype = torch.bool)
    full = torch.zeros_like(visible)
    mask_mod = lambda b, h, q, k: q >= k
    calls = []
    original = BlockMask.from_kv_blocks.__func__

    # wraps: tile_block_mask reads from_kv_blocks' signature to pick its path.
    @functools.wraps(original)
    def spy(cls, *args, **kwargs):
        calls.append(kwargs.get("compute_q_blocks", True))
        return original(cls, *args, **kwargs)

    monkeypatch.setattr(BlockMask, "from_kv_blocks", classmethod(spy))
    mask = tile_block_mask(visible, full, mask_mod, 384, 384, block_size = 128)
    # A map off the 3x3 grid takes from_kv_blocks with its own q transpose, not the precomputed q lists.
    assert calls == [True], calls
    monkeypatch.undo()
    # Compared with from_kv_blocks itself, not a fixed width: torch 2.10 sizes the q lists by the map (2 kv
    # columns), newer torch by the sequence grid (3).
    kv_num, kv_ids = _pack_ascending(visible & ~full)
    full_num, full_ids = _pack_ascending(full)
    ref = BlockMask.from_kv_blocks(
        kv_num, kv_ids, full_num, full_ids, BLOCK_SIZE = 128, mask_mod = mask_mod, seq_lengths = (384, 384),
    )
    assert torch.equal(mask.q_num_blocks, ref.q_num_blocks)
    assert torch.equal(mask.q_indices, ref.q_indices)


def test_tile_block_mask_narrow_full_map():
    from unsloth_zoo.flex_attention.sparse_blocks import tile_block_mask
    visible = torch.tensor([[True, False], [True, False]])[None, None]
    full = torch.tensor([[False], [True]])[None, None]
    mask = tile_block_mask(visible, full, lambda b, h, q, k: q >= k, 256, 256, block_size = 128)
    assert mask.full_kv_num_blocks.tolist() == [[[0, 1]]]
