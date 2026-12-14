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

"""Indexer-selected sparse attention as a flex BlockMask, not a dense [B, H, S, T] mask; block indices must reach
BlockMask.from_kv_blocks ascending (flex backward silently miscomputes on unsorted lists)."""

__all__ = [
    "sparse_flex_device_ok",
    "tile_block_mask",
    "minimax_m3_flex_attention",
    "minimax_m3_select_blocks",
    "minimax_m3_select_blocks_compressed",
    "dsa_flex_attention",
    "dsa_select_topk",
    "dsa_select_topk_compressed",
]

import functools
import os
import sys

import torch
import torch.nn.functional as F

from .sparse import additive_bias_present, record_sparse_attn, sparse_flex_enabled

_TILE = 128
_FAILED = {}
# fp32 elements per indexer score chunk (1 GiB); smaller problems run in one shot like upstream.
_SCORE_BUDGET = 1 << 28


def _count(kind, model_type):
    record_sparse_attn(kind, model_type)


def _q_ranges(q_len, per_row):
    """Under torch.compile: one chunk (a loop specialises per length; mark_dynamic fails)."""
    if torch.compiler.is_compiling():
        return [(0, q_len)]
    chunk = _q_chunk(per_row)
    return [(start, min(start + chunk, q_len)) for start in range(0, q_len, chunk)]


def _wants_attentions(module, kwargs):
    """output_attentions from the call, else the config (transformers records weights for either)."""
    wanted = kwargs.get("output_attentions")
    if wanted is None:
        wanted = getattr(getattr(module, "config", None), "output_attentions", False)
    return bool(wanted)


def in_unsloth_block():
    """True only in the per-decoder-layer compile region (fullgraph=False); _IN_BLOCK also covers
    user fullgraph=True, so only _IN_COMPILED_REGION counts; missing flag keeps model path."""
    block = sys.modules.get("unsloth.models._block_compile")
    flag = getattr(block, "_IN_COMPILED_REGION", None)
    return bool(flag) and bool(flag[0])


def _compiled_without_break():
    """Compiling where the sparse paths cannot leave the graph (any compile but Unsloth's blocks)."""
    return torch.compiler.is_compiling() and not in_unsloth_block()


def _eager_only(name):
    # Flex silently miscompiles inside an enclosing compile; patched forwards keep model path.
    if torch.compiler.is_compiling():
        raise RuntimeError(f"Unsloth: {name} runs outside torch.compile only.")


def _q_chunk(per_row = 1):
    env = os.environ.get("UNSLOTH_SPARSE_INDEXER_Q_CHUNK")
    if env:
        try:
            return max(16, int(env))
        except ValueError:
            pass
    return max(256, _SCORE_BUDGET // max(1, per_row))


@functools.lru_cache(maxsize = None)
def _device_supported(index):
    if torch.version.hip is not None:
        # ROCm runs the flex paths (checked on gfx1151 for parity with the model path); a failing call latches the fallback per shape.
        return True
    return torch.cuda.get_device_capability(index) >= (8, 0)


@functools.lru_cache(maxsize = None)
def _flex_available():
    try:
        from unsloth_zoo.flex_attention.utils import HAS_FLEX_ATTENTION
        import triton  # noqa: F401
    except Exception:
        return False
    if os.environ.get("UNSLOTH_COMPILE_DISABLE", "0") in ("1", "partial"):
        return False  # both make temporary_patches' compile a no-op: uncompiled flex is the dense math fallback
    return bool(HAS_FLEX_ATTENTION)


def sparse_flex_device_ok(query):
    return (
        sparse_flex_enabled()
        and query.is_cuda
        and query.dtype in (torch.float16, torch.bfloat16)
        and _flex_available()
        and _device_supported(query.device.index or 0)
    )


def _failure_key(kind, query, key, value):
    return (kind, query.device.index, query.dtype, query.shape[-1], value.shape[-1], query.shape[1], key.shape[1])


def _virtual_kv_heads(query, key, value):
    """Repeat KV heads to at most 4 query heads each: flex's GQA kernels lose parallelism at 16+."""
    n_q, n_kv = query.shape[1], key.shape[1]
    if os.environ.get("UNSLOTH_SPARSE_FLEX_VIRTUAL_KV", "1") == "0" or n_q // n_kv <= 4:
        return key, value
    target = n_q // 4
    if n_q % target or target % n_kv:
        return key, value
    rep = target // n_kv
    return key.repeat_interleave(rep, dim = 1), value.repeat_interleave(rep, dim = 1)


def _flex(query, key, value, block_mask, scale, score_mod = None):
    key, value = _virtual_kv_heads(query, key, value)
    # dynamic=None: static for first length (much faster if fixed), varying lengths go dynamic.
    from unsloth_zoo.flex_attention.utils import flex_attention, decode_kernel_kwargs
    # Queries under 128 rows can go to flex_decoding, which cannot compile on some torch / Triton pairs.
    return flex_attention(
        query, key, value, score_mod = score_mod, block_mask = block_mask, scale = scale,
        enable_gqa = query.shape[1] != key.shape[1], **decode_kernel_kwargs(),
    )


def _pack_ascending(selected):
    n_kv = selected.shape[-1]
    ar = torch.arange(n_kv, device = selected.device, dtype = torch.int32)
    num = selected.sum(dim = -1, dtype = torch.int32)
    # Stable: unselected tail stays ascending, as in create_block_mask's lists.
    ids = torch.where(selected, ar, n_kv).argsort(dim = -1, stable = True).to(torch.int32)
    return num, ids


@functools.lru_cache(maxsize = None)
def _from_kv_blocks_skips_q_blocks():
    import inspect
    from torch.nn.attention.flex_attention import BlockMask
    try:
        return "compute_q_blocks" in inspect.signature(BlockMask.from_kv_blocks).parameters
    except (TypeError, ValueError):
        return False


def tile_block_mask(any_tiles, all_tiles, mask_mod, q_len, kv_len, block_size = _TILE):
    from torch.nn.attention.flex_attention import BlockMask
    partial = any_tiles & ~all_tiles
    grid = (-(-q_len // block_size), -(-kv_len // block_size))
    if (
        torch.compiler.is_compiling() or not _from_kv_blocks_skips_q_blocks()
        or partial.shape != all_tiles.shape or tuple(partial.shape[-2:]) != grid
    ):
        kv_num, kv_ids = _pack_ascending(partial)
        full_num, full_ids = _pack_ascending(all_tiles)
        return BlockMask.from_kv_blocks(
            kv_num, kv_ids, full_num, full_ids,
            BLOCK_SIZE = block_size, mask_mod = mask_mod, seq_lengths = (q_len, kv_len),
        )
    # Avoids from_kv_blocks' own q transpose (a dense scatter per list), which dominated short builds.
    both = torch.stack((partial, all_tiles))
    kv_num, kv_ids = _pack_ascending(both)
    # .contiguous() as in _transpose_ordered: else flex compiles a non-bit-identical dK/dV kernel.
    q_num, q_ids = _pack_ascending(both.transpose(-2, -1).contiguous())
    mask = BlockMask.from_kv_blocks(
        kv_num[0], kv_ids[0], kv_num[1], kv_ids[1],
        BLOCK_SIZE = block_size, mask_mod = mask_mod, seq_lengths = (q_len, kv_len), compute_q_blocks = False,
    )
    mask.q_num_blocks, mask.q_indices = q_num[0], q_ids[0]
    mask.full_q_num_blocks, mask.full_q_indices = q_num[1], q_ids[1]
    return mask


def _pad_to(x, dim, size, value):
    extra = size - x.shape[dim]
    if extra <= 0:
        return x
    pad = [0, 0] * (x.dim() - 1 - dim % x.dim()) + [0, extra]
    return F.pad(x, pad, value = value)


def _broadcast_mask(mask, batch, q_len, kv_len):
    """Masks broadcast over batch/query/key like upstream; never pad or chunk singleton dims."""
    shape = (batch, *mask.shape[1:-2], q_len, kv_len)
    return mask if tuple(mask.shape) == shape else mask.expand(shape)


def _mask_fits(mask, batch, q_len, kv_len):
    """4D, head-shared, every other dimension full or broadcastable."""
    return (
        mask.dim() == 4 and mask.shape[1] == 1 and mask.shape[0] in (1, batch)
        and mask.shape[2] in (1, q_len) and mask.shape[3] in (1, kv_len)
    )


def _visible(attention_mask):
    """Additive float mask -> keep: entries at or below half the dtype minimum (and -inf) are masked."""
    return attention_mask > torch.finfo(attention_mask.dtype).min / 2


def _base_keep(attention_mask, q_pad, kv_pad, additive = False):
    # MiniMax's build_block_mask keeps only zeros of a float mask; DSA adds the mask to the scores.
    if attention_mask.dtype == torch.bool:
        keep = attention_mask
    else:
        keep = _visible(attention_mask) if additive else attention_mask == 0
    if keep.shape[1] != 1:
        keep = keep[:, :1]  # head-shared masks only (callers check)
    keep = _pad_to(_pad_to(keep, 2, q_pad, False), 3, kv_pad, False)
    return keep


def _tiles_any_all(keep, n_q, n_kv):
    shape = keep.shape[:-2]
    t = keep.reshape(*shape, n_q, _TILE, n_kv, _TILE)
    return t.any(dim = -1).any(dim = -2), t.all(dim = -1).all(dim = -2)


@torch.no_grad()
def minimax_m3_select_blocks(indexer, hidden_states, position_embeddings, past_key_values, position_ids, apply_rotary_pos_emb):
    """MiniMaxM3VLIndexer.forward with query-chunked scoring: [B, H_idx, S_q, topk] block ids, -1 padded."""
    batch, q_len, _ = hidden_states.shape
    idx_q = indexer.q_proj(hidden_states).view(batch, q_len, -1, indexer.head_dim)
    idx_q = indexer.q_norm(idx_q).transpose(1, 2)
    idx_k = indexer.k_proj(hidden_states).view(batch, q_len, 1, indexer.head_dim)
    idx_k = indexer.k_norm(idx_k).transpose(1, 2)
    cos, sin = position_embeddings
    idx_q, idx_k = apply_rotary_pos_emb(idx_q, idx_k, cos[..., : indexer.head_dim], sin[..., : indexer.head_dim])
    if past_key_values is not None:
        idx_k = past_key_values.layers[indexer.layer_idx].update_index(idx_k)

    k_len = idx_k.shape[2]
    block = indexer.block_size
    num_key_blocks = -(-k_len // block)
    pad = num_key_blocks * block - k_len
    topk = min(indexer.topk_blocks, num_key_blocks)
    k_positions = torch.arange(k_len, device = idx_q.device)
    idx_k_t = idx_k.float().transpose(-1, -2)
    out = []
    for start, end in _q_ranges(q_len, batch * indexer.num_heads * num_key_blocks * block):
        pos = position_ids[:, start:end]
        scores = torch.matmul(idx_q[:, :, start:end].float(), idx_k_t)
        token_future = k_positions[None, None, None, :] > pos[:, None, :, None]
        scores = scores.masked_fill(token_future, float("-inf"))
        if pad:
            scores = F.pad(scores, (0, pad), value = float("-inf"))
        block_scores = scores.view(batch, indexer.num_heads, end - start, num_key_blocks, block).amax(dim = -1)
        del scores
        q_block = pos // block
        if indexer.local_blocks > 0:
            local = torch.arange(indexer.local_blocks, device = idx_q.device)
            local_idx = (q_block[..., None] - local.view(1, 1, -1)).clamp(min = 0)
            local_idx = local_idx.unsqueeze(1).expand(-1, indexer.num_heads, -1, -1)
            block_scores.scatter_(-1, local_idx, float("inf"))
        topk_scores, topk_indices = block_scores.topk(topk, dim = -1)
        out.append(topk_indices.masked_fill(topk_scores == float("-inf"), -1))
    if len(out) > 1:
        _count("indexer_chunked", "minimax_m3_vl")
    return torch.cat(out, dim = 2) if len(out) > 1 else out[0]


@torch.no_grad()
def minimax_m3_select_blocks_compressed(indexer, hidden_states, position_embeddings, attention_mask, cache, apply_rotary_pos_emb, select_topk_indices):
    """MiniMaxM3VLIndexer.forward on the transformers 5.26+ layout (right-aligned cumulative count mask, keys stored
    through update_compressed_states) with query-chunked scoring: the same cache write and per-query selection, so
    (block ids [B, H_idx, S_q, topk] -1 padded, physical token ids for eager / SDPA else None)."""
    batch, q_len, _ = hidden_states.shape
    head_dim = indexer.head_dim
    idx_q = indexer.q_norm(indexer.q_proj(hidden_states).view(batch, q_len, -1, head_dim)).transpose(1, 2)
    idx_k = indexer.k_norm(indexer.k_proj(hidden_states).view(batch, q_len, 1, head_dim)).transpose(1, 2)
    cos, sin = position_embeddings
    idx_q, idx_k = apply_rotary_pos_emb(idx_q, idx_k, cos[..., :head_dim], sin[..., :head_dim])

    # Blocks are anchored to physical KV slots, as upstream.
    physical_counts = torch.arange(attention_mask.shape[-1], device = attention_mask.device) + attention_mask[:, :1]
    query_positions = physical_counts[:, -q_len:] - 1
    if cache is not None:
        idx_k = cache.update_compressed_states(idx_k.squeeze(1), indexer.layer_idx, physical_counts, q_len).unsqueeze(1)

    k_len = idx_k.shape[2]
    device = idx_k.device
    key_positions = torch.arange(k_len, device = device)
    mask_positions = (key_positions - attention_mask[:, :1]).clamp_max(attention_mask.shape[-1] - 2)
    key_valid = attention_mask.diff(dim = -1).gather(1, mask_positions) > 0
    block = indexer.block_size
    num_blocks = -(-k_len // block)
    pad = num_blocks * block - k_len
    topk = min(indexer.topk_blocks, num_blocks)
    tokens = indexer.config._attn_implementation in ("eager", "sdpa")
    block_positions = torch.arange(num_blocks, device = device)
    offsets = torch.arange(block, device = device)
    idx_k_t = idx_k.float().transpose(-1, -2)

    ranges = _q_ranges(q_len, batch * indexer.num_heads * num_blocks * block)
    blocks_out = tokens_out = None
    for start, end in ranges:
        qpos = query_positions[:, start:end]
        visible = (key_positions <= qpos[..., None]) & key_valid[:, None, :]
        scores = torch.matmul(idx_q[:, :, start:end].float(), idx_k_t)
        scores = scores.masked_fill(~visible[:, None], float("-inf"))
        if pad:
            scores = F.pad(scores, (0, pad), value = float("-inf"))
        block_scores = scores.unflatten(-1, (num_blocks, block)).amax(dim = -1)
        del scores
        if indexer.local_blocks > 0:
            distance = qpos[..., None] // block - block_positions
            local = (distance >= 0) & (distance < indexer.local_blocks)
            block_scores = block_scores.masked_fill(local[:, None] & (block_scores != float("-inf")), float("inf"))
        block_indices = select_topk_indices(block_scores, indexer.topk_blocks)
        del block_scores
        token_indices = None
        if tokens:
            indices = (block_indices[..., None] * block + offsets).flatten(-2).clamp_min(-1)
            visible = visible[:, None].expand(-1, indexer.num_heads, -1, -1)
            valid = visible.gather(-1, indices.clamp(0, k_len - 1)) & (indices < k_len)
            token_indices = indices.masked_fill(~valid, -1)
            del indices, valid
        if len(ranges) == 1:
            return block_indices, token_indices
        if blocks_out is None:
            blocks_out = block_indices.new_empty((batch, indexer.num_heads, q_len, topk))
            if tokens:
                tokens_out = token_indices.new_empty((batch, indexer.num_heads, q_len, topk * block))
        blocks_out[:, :, start:end].copy_(block_indices)
        if tokens:
            tokens_out[:, :, start:end].copy_(token_indices)
    _count("indexer_chunked", "minimax_m3_vl")
    return blocks_out, tokens_out


def minimax_m3_flex_attention(query, key, value, block_indices, attention_mask, position_ids, scaling, block_size):
    """Flex attention keeping exactly MiniMaxM3VLIndexer.build_block_mask's pairs; returns [B, S, H, D]."""
    _eager_only("minimax_m3_flex_attention")
    batch, n_heads, q_len, _ = query.shape
    kv_len = key.shape[2]
    n_idx = block_indices.shape[1]
    group = n_heads // n_idx
    n_q = -(-q_len // _TILE)
    n_kv = -(-kv_len // _TILE)
    q_pad, kv_pad = n_q * _TILE, n_kv * _TILE
    num_key_blocks = -(-kv_len // block_size)
    per_block = block_size // _TILE

    # Spare last column absorbs the -1 slots.
    safe = block_indices.masked_fill(block_indices < 0, num_key_blocks).long()
    sel = torch.zeros(batch, n_idx, q_pad, num_key_blocks + 1, dtype = torch.bool, device = query.device)
    sel[:, :, :q_len].scatter_(-1, safe, True)
    # Spare column dropped before the mask_mod captures it: its static width cost a recompile.
    sel = sel[..., :num_key_blocks].contiguous()
    sel_tiles = sel.repeat_interleave(per_block, dim = -1)[..., :n_kv]
    sel_tiles = sel_tiles.view(batch, n_idx, n_q, _TILE, n_kv)
    sel_any, sel_all = sel_tiles.any(dim = 3), sel_tiles.all(dim = 3)

    if attention_mask is None:
        # Contiguous: an expanded position_ids (stride 0) recompiled on its stride guard.
        pos = _pad_to(position_ids.to(torch.int64), 1, q_pad, -1).contiguous()  # padded rows keep nothing
        pos_t = pos.view(batch, n_q, _TILE)
        q_max, q_min = pos_t.max(dim = -1).values, pos_t.min(dim = -1).values
        tile_start = torch.arange(n_kv, device = query.device) * _TILE
        tile_end = tile_start + _TILE - 1
        base_any = (tile_start[None, None, :] <= q_max[..., None]).unsqueeze(1)
        base_all = ((tile_end[None, None, :] <= q_min[..., None]) & (tile_end < kv_len)[None, None, :]).unsqueeze(1)
        base = None
    else:
        base = _base_keep(_broadcast_mask(attention_mask, batch, q_len, kv_len), q_pad, kv_pad)
        base_any, base_all = _tiles_any_all(base, n_q, n_kv)
        pos = None

    any_tiles = (sel_any & base_any).repeat_interleave(group, dim = 1)
    all_tiles = (sel_all & base_all).repeat_interleave(group, dim = 1)

    if base is None:
        def mask_mod(b, h, q_idx, kv_idx):
            return sel[b, h // group, q_idx, kv_idx // block_size] & (kv_idx <= pos[b, q_idx])
    else:
        # [B, S, T] with one index per dim: torch 2.10's flex tracing breaks on constant subscripts.
        base3 = base[:, 0].expand(batch, -1, -1).contiguous()

        def mask_mod(b, h, q_idx, kv_idx):
            return sel[b, h // group, q_idx, kv_idx // block_size] & base3[b, q_idx, kv_idx]

    block_mask = tile_block_mask(any_tiles, all_tiles, mask_mod, q_len, kv_len)
    out = _flex(query, key, value, block_mask, scaling)
    _count("flex", "minimax_m3_vl")
    return out.transpose(1, 2).contiguous()


def minimax_m3_flex_eligible(module, query, key, attention_mask, kwargs):
    indexer = module.indexer
    if indexer is None or module.config._attn_implementation not in ("eager", "sdpa"):
        return False
    if key.shape[2] <= indexer.topk_blocks * indexer.block_size or query.shape[2] < 16:
        return False
    if indexer.block_size % _TILE or _wants_attentions(module, kwargs) or _compiled_without_break():
        return False
    if module.training and module.attention_dropout:
        return False
    if attention_mask is not None and not _mask_fits(attention_mask, query.shape[0], query.shape[2], key.shape[2]):
        return False
    if not sparse_flex_device_ok(query):
        return False
    return _failure_key("minimax_m3", query, key, key) not in _FAILED


@torch.no_grad()
def dsa_select_topk(indexer, hidden_states, q_resid, position_embeddings, attention_mask, past_key_values, apply_rope, model_type = "dsa"):
    """DSA indexer forward with query-chunked scoring (upstream: 16 GiB fp32 at S = T = 8192): [B, S, topk] int32."""
    batch_size, seq_len, _ = hidden_states.shape
    cos, sin = position_embeddings
    q = indexer.wq_b(q_resid).view(batch_size, seq_len, indexer.n_heads, indexer.head_dim)
    q_rot, q_pass = torch.split(q, [indexer.qk_rope_head_dim, indexer.head_dim - indexer.qk_rope_head_dim], dim = -1)
    k = indexer.k_norm(indexer.wk(hidden_states)).unsqueeze(2)
    k_rot, k_pass = torch.split(k, [indexer.qk_rope_head_dim, indexer.head_dim - indexer.qk_rope_head_dim], dim = -1)
    q_rot, k_rot = apply_rope(q_rot, k_rot, cos, sin, unsqueeze_dim = 2)
    q = torch.cat([q_rot, q_pass], dim = -1)
    k = torch.cat([k_rot, k_pass], dim = -1).squeeze(2)
    if past_key_values is not None:
        k = past_key_values.update_indexer(k, indexer.layer_idx)
    # einsum, not matmul with k as [B, 1, D, T]: for B > 1 that broadcast copies the keys once per query row.
    k_f = k.float()  # [B, T, D]
    w_dtype = indexer.weights_proj.weight.dtype
    # Cast only when needed: on macOS unsloth wraps Tensor.to, which fullgraph compile cannot trace.
    x = hidden_states if hidden_states.dtype == w_dtype else hidden_states.to(w_dtype)
    weights = indexer.weights_proj(x).float() * (indexer.n_heads ** -0.5)
    topk = min(indexer.index_topk, k.shape[1])
    attention_mask = _broadcast_mask(attention_mask, batch_size, seq_len, k.shape[1])
    ranges = _q_ranges(seq_len, batch_size * indexer.n_heads * k.shape[1])
    out = None
    if len(ranges) > 1:
        out = torch.empty((batch_size, seq_len, topk), device = q.device, dtype = torch.int32)
    for start, end in ranges:
        scores = torch.einsum("bshd,btd->bsht", q[:, start:end].float(), k_f)
        if isinstance(indexer.softmax_scale, (float, int)):
            scores.mul_(indexer.softmax_scale)
        else:
            scores = scores * indexer.softmax_scale
        scores.relu_()
        index_scores = torch.matmul(weights[:, start:end].unsqueeze(-2), scores).squeeze(-2)
        del scores
        mask = attention_mask[:, start:end]
        if mask.dtype == torch.bool:
            index_scores.masked_fill_(~mask, float("-inf"))
        else:
            index_scores = index_scores + mask
        indices = index_scores.topk(topk, dim = -1).indices
        if out is None:
            return indices.to(torch.int32)
        out[:, start:end].copy_(indices)
        del indices, index_scores
    _count("indexer_chunked", model_type)
    return out


def dsa_select_topk_compressed(indexer, hidden_states, q_resid, position_embeddings, attention_mask, cache, apply_rope, modeling, model_type = "dsa"):
    """DSA indexer forward on the transformers 5.26+ layout (keys compacted to valid-token ranks, a right-aligned
    cumulative valid-token count mask), scored in query chunks: the same key cache writes and the same
    select_indexer_tokens selection per query, [B, S, index_topk] int32 physical KV indices, -1 where unavailable."""
    batch_size, seq_len, _ = hidden_states.shape
    cos, sin = position_embeddings
    q = indexer.wq_b(q_resid).view(batch_size, seq_len, indexer.n_heads, indexer.head_dim)
    q_rot, q_pass = torch.split(q, [indexer.qk_rope_head_dim, indexer.head_dim - indexer.qk_rope_head_dim], dim = -1)
    k = indexer.k_norm(indexer.wk(hidden_states)).unsqueeze(2)
    k_rot, k_pass = torch.split(k, [indexer.qk_rope_head_dim, indexer.head_dim - indexer.qk_rope_head_dim], dim = -1)
    q_rot, k_rot = apply_rope(q_rot, k_rot, cos, sin, unsqueeze_dim = 2)
    q = torch.cat([q_rot, q_pass], dim = -1)
    k = torch.cat([k_rot, k_pass], dim = -1).squeeze(2)
    # Upstream helpers; the patch checks they ignore their **kwargs, so none are passed.
    k = modeling.prepare_indexer_keys(k, attention_mask)
    if cache is not None:
        k = cache.update_compressed_states(k, indexer.layer_idx, attention_mask, seq_len)
    k_f = k.float()  # [B, T, D]; einsum, not matmul with [B, 1, D, T] keys (copied per query row for B > 1)
    w_dtype = indexer.weights_proj.weight.dtype
    x = hidden_states if hidden_states.dtype == w_dtype else hidden_states.to(w_dtype)
    weights = indexer.weights_proj(x).float() * (indexer.n_heads ** -0.5)

    # select_indexer_tokens: per-row visible rank bounds over the whole call (cummax runs along the queries).
    mask = torch.atleast_2d(attention_mask)
    counts = mask[:, -(seq_len + 1):, None]
    increments = counts.diff(dim = 1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
    first_token = torch.where(increments > 1, query_counts - 1, 0).cummax(dim = 1)[0]
    num_keys = k.shape[1]
    candidates = torch.arange(num_keys, device = k.device)
    budget = indexer.index_topk

    ranges = _q_ranges(seq_len, batch_size * indexer.n_heads * num_keys)
    out = None
    if len(ranges) > 1:
        out = torch.empty((batch_size, seq_len, budget), device = q.device, dtype = torch.int32)
    for start, end in ranges:
        scores = torch.einsum("bshd,btd->bsht", q[:, start:end].float(), k_f)
        scores = F.relu(scores * indexer.softmax_scale)
        index_scores = torch.matmul(weights[:, start:end].unsqueeze(-2), scores).squeeze(-2)
        del scores
        invalid = (candidates < first_token[:, start:end]) | (candidates >= query_counts[:, start:end])
        index_scores = index_scores.masked_fill(invalid, float("-inf"))
        indices = modeling.select_topk_indices(index_scores, budget)
        del index_scores, invalid
        if indices.shape[-1] < budget:
            indices = F.pad(indices, (0, budget - indices.shape[-1]), value = -1)
        indices = (
            torch.searchsorted(mask, indices.flatten(1), right = True, out_int32 = True).reshape_as(indices)
            - 1
            + mask[0, 0]
        )
        if out is None:
            return indices.to(torch.int32)
        out[:, start:end].copy_(indices)
        del indices
    _count("indexer_chunked", model_type)
    return out


def dsa_flex_attention(query, key, value, topk_indices, attention_mask, scaling, model_type = "dsa"):
    """Flex attention over top-k AND base mask ([B, S, H, D_v]); BlockMask cached on topk_indices
    for GLM's shared layers; float mask: <= half dtype min or -inf masked, else added."""
    _eager_only("dsa_flex_attention")
    cached = getattr(topk_indices, "_unsloth_dsa_flex", None)
    if cached is not None and cached[0] is attention_mask and cached[1] == key.shape[2]:
        _count("flex_reused", model_type)
        block_mask, bias = cached[2], cached[3]
    else:
        batch, _, q_len, _ = query.shape
        kv_len = key.shape[2]
        n_q, n_kv = -(-q_len // _TILE), -(-kv_len // _TILE)
        q_pad, kv_pad = n_q * _TILE, n_kv * _TILE
        keep = torch.zeros(batch, q_pad, kv_pad, dtype = torch.bool, device = query.device)
        keep[:, :q_len].scatter_(-1, topk_indices.long(), True)
        mask = _broadcast_mask(attention_mask, batch, q_len, kv_len)
        base = _base_keep(mask, q_pad, kv_pad, additive = True)[:, 0]
        keep &= base
        any_tiles, all_tiles = _tiles_any_all(keep, n_q, n_kv)
        bias = None
        if mask.dtype != torch.bool:
            values = mask[:, 0]
            if additive_bias_present(values, _visible(values), "dsa"):
                # Finite biases (not just 0 / masked): added through score_mod like upstream's additive mask.
                bias = _pad_to(_pad_to(torch.where(_visible(values), values, 0), 1, q_pad, 0), 2, kv_pad, 0)
                bias = bias.expand(batch, -1, -1)

        def mask_mod(b, h, q_idx, kv_idx):
            return keep[b, q_idx, kv_idx]

        block_mask = tile_block_mask(any_tiles.unsqueeze(1), all_tiles.unsqueeze(1), mask_mod, q_len, kv_len)
        try:
            topk_indices._unsloth_dsa_flex = (attention_mask, kv_len, block_mask, bias)
        except Exception:
            pass
    score_mod = None
    if bias is not None:
        def score_mod(score, b, h, q_idx, kv_idx):
            return score + bias[b, q_idx, kv_idx]
    out = _flex(query, key, value, block_mask, scaling, score_mod)
    _count("flex", model_type)
    return out.transpose(1, 2).contiguous()


def dsa_flex_eligible(module, query, key, value, attention_mask, kwargs, min_keys):
    """Flex is used above the budget (or from min_keys, UNSLOTH_SPARSE_ATTN_DSA_MIN_KEYS); its memory stays flat where
    the dense mask grows with S^2, even if cuDNN SDPA is a little faster (H100, torch 2.14)."""
    if module.config._attn_implementation not in ("eager", "sdpa"):
        return False
    budget = int(module.config.index_topk)
    if key.shape[2] <= budget or query.shape[2] < 16 or _wants_attentions(module, kwargs):
        return False
    if _compiled_without_break():
        return False
    if min_keys is not None and key.shape[2] < min_keys:
        return False
    if module.training and module.attention_dropout:
        return False
    if attention_mask is None or not _mask_fits(attention_mask, query.shape[0], query.shape[2], key.shape[2]):
        return False
    if not sparse_flex_device_ok(query):
        return False
    if _failure_key("dsa", query, key, value) in _FAILED:
        return False
    return True


def record_failure(kind, query, key, value, error):
    _FAILED[_failure_key(kind, query, key, value)] = repr(error)[:500]
    _count("fallback", kind)
