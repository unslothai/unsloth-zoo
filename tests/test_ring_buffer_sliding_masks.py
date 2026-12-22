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

"""transformers' static sliding cache as a ring buffer: kv_offset is a [kv_length] tensor, slot j holds position
j + kv_offset[j] (negative: not written yet)."""

import os

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import pytest
import torch

flex = pytest.importorskip("torch.nn.attention.flex_attention")

from unsloth_zoo.flex_attention import decode as D  # noqa: E402

if not D._HAS_SEQ_LENGTHS:
    pytest.skip("BlockMask without seq_lengths", allow_module_level = True)

WINDOWS = (39, 200, 300)
PADS = (0, 7, 45)


def _offsets(q, q_len, window):
    """The cache's get_mask_sizes after q tokens."""
    if q_len > 1:
        return torch.tensor(q - window).expand(window + q_len)
    return (torch.tensor(q) - torch.arange(window)) // window * window


def _written(q, q_len, window):
    """Position of every slot by replaying the writes, -1 where nothing was written."""
    if q_len > 1:
        return torch.arange(q - window, q + q_len).clamp(min = -1)
    slots = torch.full((window,), -1)
    for position in range(q + 1):
        slots[position % window] = position
    return slots


def _padding(total):
    mask = torch.ones(len(PADS), total, dtype = torch.long)
    for row, pad in enumerate(PADS):
        mask[row, :min(pad, total - 1)] = 0
    return mask


def _expected(q, q_len, window, padding):
    positions = _written(q, q_len, window)[None]
    query = torch.arange(q, q + q_len)[:, None]
    allowed = (positions >= 0) & (positions <= query) & (positions > query - window)
    if padding is None:
        return allowed[None].expand(len(PADS), -1, -1)
    return allowed[None] & padding.bool()[:, positions[0].clamp(min = 0)][:, None]


def _effective(block_mask, q_len, kv_length):
    """[B, Q, KV] flex attends to: a listed block (full, or partial and mask_mod)."""
    rows = len(PADS)
    dense = flex.create_mask(block_mask.mask_mod, rows, 1, q_len, kv_length, device = "cpu")[:, 0]
    block_q, block_kv = block_mask.BLOCK_SIZE

    def listed(count, index):
        out = torch.zeros(rows, q_len, kv_length, dtype = torch.bool)
        if count is None:
            return out
        for b in range(rows):
            for i in range(count.shape[-1]):
                for j in index[b, 0, i, : int(count[b, 0, i])].tolist():
                    out[b, i * block_q:(i + 1) * block_q, j * block_kv:(j + 1) * block_kv] = True
        return out
    return listed(block_mask.full_kv_num_blocks, block_mask.full_kv_indices) | (
        listed(block_mask.kv_num_blocks, block_mask.kv_indices) & dense
    )


def _steps(window):
    return sorted({0, 1, window // 2, window - 1, window, window + 1, window + 130, 2 * window, 3 * window + 5})


def _mask_function(window):
    from transformers.masking_utils import sliding_window_causal_mask_function
    return sliding_window_causal_mask_function(window)


@pytest.mark.parametrize("padded", [True, False])
@pytest.mark.parametrize("window", WINDOWS)
def test_decode_block_mask_reads_slot_positions(window, padded):
    for q in _steps(window):
        padding = _padding(q + 1) if padded else None
        block_mask = D.decode_block_mask(
            len(PADS), window, torch.tensor(q), _offsets(q, 1, window), mask_function = _mask_function(window),
            attention_mask = padding, device = "cpu",
        )
        want = _expected(q, 1, window, padding)
        assert torch.equal(_effective(block_mask, 1, window), want), q
        assert torch.equal(D.dense_decode_mask(block_mask)[:, 0].expand(len(PADS), -1, -1), want), q


@pytest.mark.parametrize("padded", [True, False])
@pytest.mark.parametrize("q_len", [1, 5, 150])
@pytest.mark.parametrize("window", WINDOWS)
def test_gpt_oss_flex_mask_reads_slot_positions(monkeypatch, window, q_len, padded):
    import unsloth_zoo.flex_attention.utils as U
    from unsloth_zoo.temporary_patches.gpt_oss import _gpt_oss_flex_mask
    monkeypatch.setattr(U, "compiled_create_block_mask", flex.create_block_mask, raising = False)
    for q in _steps(window)[1:]:
        padding = _padding(q + q_len) if padded else None
        offsets = _offsets(q, q_len, window)
        block_mask = _gpt_oss_flex_mask(
            batch_size = len(PADS), q_length = q_len, kv_length = len(offsets), q_offset = torch.tensor(q),
            kv_offset = offsets, mask_function = _mask_function(window), attention_mask = padding, device = "cpu",
        )
        assert torch.equal(
            _effective(block_mask, q_len, len(offsets)), _expected(q, q_len, window, padding)
        ), q


def test_decode_graph_refill_keeps_its_shapes_as_the_ring_wraps():
    window = 200
    mask_at = lambda q: D.decode_block_mask(
        len(PADS), window, torch.tensor(q), _offsets(q, 1, window), mask_function = _mask_function(window),
        attention_mask = _padding(q + 1), device = "cpu",
    )
    first = mask_at(50)
    tensors, rebuild = first._unsloth_graph_closure
    static = tuple(t.clone() for t in tensors)
    mask_mod = rebuild(static)
    for q in (51, 199, 200, 201, 455):
        new = mask_at(q)
        fresh = new._unsloth_graph_closure[0]
        assert [(t.shape, t.stride()) for t in fresh] == [(t.shape, t.stride()) for t in tensors], q
        assert new.mask_mod.__code__ is first.mask_mod.__code__
        assert new._unsloth_mask_identity == first._unsloth_mask_identity
        for dst, src in zip(static, fresh):
            dst.copy_(src)
        new.mask_mod = mask_mod
        assert torch.equal(_effective(new, 1, window), _expected(q, 1, window, _padding(q + 1))), q


def test_transformers_flex_mask_takes_one_offset_per_key():
    from transformers import masking_utils
    from unsloth_zoo.temporary_patches.misc import patch_transformers_masks
    patch_transformers_masks()
    if not hasattr(masking_utils, "add_offsets_to_mask_function"):
        pytest.skip("no add_offsets_to_mask_function")
    window = 39
    for q, q_len in ((60, 1), (78, 1), (60, 5)):
        offsets = _offsets(q, q_len, window)
        mask_mod = masking_utils.add_offsets_to_mask_function(_mask_function(window), torch.tensor(q), offsets)
        block_mask = flex.create_block_mask(mask_mod, len(PADS), None, q_len, len(offsets), device = "cpu")
        assert torch.equal(_effective(block_mask, q_len, len(offsets)), _expected(q, q_len, window, None))


def test_ring_buffer_cache_layer_through_the_mask_interface():
    """The installed transformers' own cache layer and flex mask."""
    import inspect
    from transformers import cache_utils, masking_utils
    from unsloth_zoo.temporary_patches.misc import patch_transformers_masks
    if "slots" not in inspect.getsource(cache_utils.StaticSlidingWindowLayer.get_mask_sizes):
        pytest.skip("this transformers rolls the window")
    patch_transformers_masks()
    window = 39
    layer = cache_utils.StaticSlidingWindowLayer(max_cache_len = 400, sliding_window = window)
    states = lambda n: torch.zeros(len(PADS), 1, n, 4)
    q = 0
    for q_len in [20] + [1] * 25 + [5] + [1] * 45:
        kv_length, kv_offset = layer.get_mask_sizes(q_len)
        if q:
            padding = _padding(q + q_len).bool()
            kw = dict(
                batch_size = len(PADS), q_length = q_len, kv_length = kv_length, q_offset = layer.cumulative_length,
                kv_offset = kv_offset, mask_function = _mask_function(window), attention_mask = padding, device = "cpu",
            )
            want = _expected(q, q_len, window, padding)
            assert torch.equal(masking_utils.sdpa_mask(**kw, allow_is_causal_skip = False).expand(len(PADS), 1, -1, -1)[:, 0], want), q
            with torch.compiler.set_stance("force_eager"):
                assert torch.equal(_effective(masking_utils.flex_attention_mask(**kw), q_len, kv_length), want), q
            if q_len == 1:
                block_mask = D.decode_block_mask(
                    len(PADS), kv_length, layer.cumulative_length, kv_offset, mask_function = kw["mask_function"],
                    attention_mask = padding, device = "cpu",
                )
                assert torch.equal(_effective(block_mask, 1, kv_length), want), q
        layer.update(states(q_len), states(q_len))
        q += q_len
