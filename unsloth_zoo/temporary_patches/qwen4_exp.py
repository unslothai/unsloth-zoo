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

"""Qwen4Exp: grouped-GEMM MoE; QSA fast path (UNSLOTH_QWEN4_EXP_FAST_QSA=0 disables); sparse
attention (UNSLOTH_QWEN4_EXP_SPARSE_ATTN=0 disables); UNSLOTH_QWEN4_EXP_VECTORISED_QSA=0 keeps
the per-query loop; ~102 GB PLE table streamed unless UNSLOTH_FROZEN_TABLE=gpu"""

__all__ = ["patch_qwen4_exp", "patch_qwen4_exp_frozen_table"]

import inspect
import os
import sys
import weakref

import torch

from .common import TEMPORARY_PATCHES, UNSLOTH_ENABLE_LOGGING
from .utils import patch_function, logger

def _fast_qsa_enabled():
    return os.environ.get("UNSLOTH_QWEN4_EXP_FAST_QSA", "1") != "0"


def _vectorised_qsa_enabled():
    return os.environ.get("UNSLOTH_QWEN4_EXP_VECTORISED_QSA", "1") != "0"


QWEN4_EXP_INDEXER_STATS = {"vectorised": 0}


_reference_qsa_forward = None
# Reference: additive float mask up to transformers 5.22; 5.23 returns the boolean selection.
_qsa_returns_float_mask = True


def qwen4_exp_qsa_indexer_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None,
                                  **kwargs):
    # Compiler copies this source into its cache: use only `torch`, `self`, the lazy import.
    if (
        attention_mask is not None
        and attention_mask.dim() == 4
        and attention_mask.shape[-1] < self.token_budget + self.compress_ratio
    ):
        if past_key_values is not None:
            batch_size, seq_length, _ = hidden_states.shape
            token_k = self.index_qk_proj(hidden_states)[..., self.index_n_heads * self.index_head_dim:]
            raw_keys = token_k.reshape(batch_size, seq_length, -1, self.index_head_dim).squeeze(2)
            past_key_values.update_indexer(raw_keys, self.layer_idx)
        if attention_mask.dtype == torch.bool:
            return attention_mask
        from unsloth_zoo.temporary_patches.qwen4_exp import _qsa_returns_float_mask
        if not _qsa_returns_float_mask:
            return attention_mask == 0
        return torch.where(
            attention_mask == 0, attention_mask.new_zeros(()), torch.finfo(attention_mask.dtype).min
        )
    if past_key_values is None:
        from unsloth_zoo.temporary_patches.qwen4_exp import _qwen4_exp_vectorised_indexer_mask
        selected_token_mask = _qwen4_exp_vectorised_indexer_mask(self, hidden_states, position_embeddings, attention_mask)
        if selected_token_mask is not None:
            return selected_token_mask
    from unsloth_zoo.temporary_patches.qwen4_exp import qwen4_exp_qsa_indexer_forward_guarded
    return qwen4_exp_qsa_indexer_forward_guarded(
        self, hidden_states, position_embeddings, attention_mask, past_key_values, **kwargs
    )


@torch.compiler.disable
def _qwen4_exp_vectorised_indexer_mask(indexer, hidden_states, position_embeddings, attention_mask):
    """transformers' indexer mask (no cache) without its per-query host-sync loop, or None to run the loop.
    Ties are resolved the reference's way unless UNSLOTH_QWEN4_EXP_EXACT_TIES=0, so tokens match the loop."""
    if not _vectorised_qsa_enabled():
        return None
    if (
        not isinstance(attention_mask, torch.Tensor)
        or attention_mask.dim() != 4
        or attention_mask.shape[1] != 1
        or attention_mask.shape[-1] != hidden_states.shape[1]
    ):
        return None
    import sys
    from unsloth_zoo.sparse_attention import qsa_select_tokens
    rope = getattr(sys.modules.get(type(indexer).__module__), "apply_rotary_pos_emb", None)
    if rope is None:   # a subclass defined elsewhere
        from transformers.models.qwen4_exp import modeling_qwen4_exp
        rope = modeling_qwen4_exp.apply_rotary_pos_emb
    with torch.no_grad():
        selected = qsa_select_tokens(indexer, hidden_states, tuple(position_embeddings), attention_mask, rope,
                                     exact_ties=os.environ.get("UNSLOTH_QWEN4_EXP_EXACT_TIES", "1") != "0")
    if selected is None:
        return None
    kv_length = attention_mask.shape[-1]
    # As the reference: every -1 is scattered to an extra last slot, which is dropped.
    selected_token_mask = torch.zeros(
        (*selected.shape[:-1], kv_length + 1), device=attention_mask.device, dtype=torch.bool
    )
    scatter_indices = torch.where(selected >= 0, selected.long(), kv_length)
    selected_token_mask = selected_token_mask.scatter(-1, scatter_indices, True)[..., :kv_length].unsqueeze(1)
    if not torch.compiler.is_compiling():
        QWEN4_EXP_INDEXER_STATS["vectorised"] += 1
    if attention_mask.is_floating_point() and _qsa_returns_float_mask:
        return torch.where(selected_token_mask, attention_mask.new_zeros(()), torch.finfo(attention_mask.dtype).min)
    return selected_token_mask


def qwen4_exp_qsa_indexer_forward_guarded(self, hidden_states, position_embeddings, attention_mask,
                                          past_key_values=None, **kwargs):
    """Filled slots only under UNSLOTH_QWEN4_EXP_FAST_QSA=0; unfilled ones overrun positions."""
    # Compiler copies this source into its cache: use only `torch`, `self`, the arguments, the lazy import.
    if attention_mask is not None and attention_mask.dim() == 4:
        n_positions = position_embeddings[0].shape[-2]
        if attention_mask.shape[-1] > n_positions:
            filled = torch.arange(attention_mask.shape[-1], device=attention_mask.device) < n_positions
            if attention_mask.dtype == torch.bool:
                attention_mask = attention_mask & filled
            elif attention_mask.is_floating_point():
                attention_mask = attention_mask.masked_fill(~filled, torch.finfo(attention_mask.dtype).min)
    from unsloth_zoo.temporary_patches.qwen4_exp import _reference_qsa_forward
    return _reference_qsa_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values, **kwargs)


_reference_attention_forward = None
QWEN4_EXP_SPARSE_STATS = {"sparse": 0, "reference": 0, "cached_decode": 0}


def _sparse_attn_enabled():
    return os.environ.get("UNSLOTH_QWEN4_EXP_SPARSE_ATTN", "1") != "0"


def _qwen4_exp_sparse_attention(module, hidden_states, position_embeddings, attention_mask, past_key_values, kwargs):
    """transformers' Qwen4ExpTextAttention.forward (5.22 / 5.23) on the selected tokens only, or None to run it."""
    indexer = module.indexer
    # The configured default counts too (transformers resolves output_attentions from the config).
    output_attentions = kwargs.get("output_attentions")
    if output_attentions is None:
        output_attentions = getattr(module.config, "output_attentions", False)
    if not _sparse_attn_enabled() or output_attentions:
        return None
    # One selection is shared by every head: a per-head mask ([b, h > 1, s, n]) keeps the reference.
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.dim() != 4 or attention_mask.shape[1] != 1:
        return None
    seq = hidden_states.shape[1]
    if attention_mask.shape[-1] != seq or seq < indexer.token_budget + indexer.compress_ratio:
        return None
    if module.training and module.attention_dropout:
        return None
    # Only prefill into an empty cache is sparse. Probed after the shape checks: a StaticCache answers with a tensor.
    if past_key_values is not None:
        try:
            if past_key_values.get_seq_length(module.layer_idx) != 0:
                return None
        except Exception:
            return None
    import sys
    from unsloth_zoo.sparse_attention import qsa_select_tokens, sparse_gqa_attn, sparse_gqa_fast_path
    # No kernel for QSA on this device (T4 / sm75: no flex, Triton without tensor cores): transformers' own path.
    # Probes have the real [b, h, s, d] shapes (the flex membership-table budget is b * s * s) without allocating.
    batch = hidden_states.shape[0]
    point = hidden_states.new_empty(())
    probe_q = point.expand(batch, module.config.num_attention_heads, seq, module.head_dim)
    probe_kv = point.expand(batch, module.config.num_key_value_heads, seq, module.head_dim)
    if not sparse_gqa_fast_path(probe_q, probe_kv, probe_kv):
        return None
    rope = getattr(sys.modules.get(type(module).__module__), "apply_rotary_pos_emb", None)
    if rope is None:   # a subclass defined elsewhere
        from transformers.models.qwen4_exp import modeling_qwen4_exp
        rope = modeling_qwen4_exp.apply_rotary_pos_emb
    position_embeddings = tuple(position_embeddings)
    # Traced: run attention eagerly with the selection (same break count); the traced path lacks flex and is 16x slower.
    fused = torch.compiler.is_compiling() and past_key_values is None
    if not fused:
        with torch.no_grad():
            selected = qsa_select_tokens(indexer, hidden_states, position_embeddings, attention_mask, rope,
                                         past_key_values = past_key_values)
        if selected is None:
            return None

    cos, sin = (x[:, -seq:, :] for x in position_embeddings)
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, module.head_dim)
    query_states, gate = torch.chunk(module.q_proj(hidden_states).view(*input_shape, -1, module.head_dim * 2), 2, dim=-1)
    gate = gate.reshape(*input_shape, -1)
    query_states = module.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = module.k_norm(module.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = module.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    query_states, key_states = rope(query_states, key_states, cos, sin)
    # fp32 RoPE tables promote Q / K (4-bit / fp16 projections): back to the projection dtype, which the kernels
    # take (the compiler's reference rewrite instead upcasts V; the attention math is the same up to rounding).
    if query_states.dtype != value_states.dtype:
        query_states = query_states.to(value_states.dtype)
        key_states = key_states.to(value_states.dtype)
    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, module.layer_idx)
    if fused:
        attn_output = _select_and_attend(indexer, hidden_states, position_embeddings, attention_mask, rope,
                                         query_states, key_states, value_states, module.scaling)
        if attn_output is None:   # not interval-shaped: the reference (projections recomputed there)
            return None
    else:
        attn_output = sparse_gqa_attn(query_states, key_states, value_states, selected, module.scaling)
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = (attn_output * torch.sigmoid(gate)).to(value_states.dtype)
    return module.o_proj(attn_output), None


@torch.compiler.disable
def _select_and_attend(indexer, hidden_states, position_embeddings, attention_mask, rope, query, key, value, scaling):
    """QSA selection + sparse attention outside any trace (eager dispatch); None when the mask is not interval-shaped."""
    from unsloth_zoo.sparse_attention import qsa_select_tokens, sparse_gqa_attn
    with torch.no_grad():
        selected = qsa_select_tokens(indexer, hidden_states, position_embeddings, attention_mask, rope)
    if selected is None:
        return None
    return sparse_gqa_attn(query, key, value, selected, scaling)


def _cached_decode_enabled():
    return os.environ.get("UNSLOTH_QWEN4_EXP_CACHED_DECODE", "1") != "0"


# Measured break-even (L4, Qwen3.8 dims: 0.86x at 8K, 1.20x at 32K); shorter contexts keep the reference.
_CACHED_DECODE_MIN_CONTEXT = 24576


def _cached_decode_min_context():
    try:
        return int(os.environ.get("UNSLOTH_QWEN4_EXP_CACHED_DECODE_MIN_CONTEXT", _CACHED_DECODE_MIN_CONTEXT))
    except ValueError:
        return _CACHED_DECODE_MIN_CONTEXT


# Longer steps (chunked prefill) keep the reference: gathered K / V rows grow with query rows x budget.
_CACHED_DECODE_MAX_QUERY = 16
# Device counter of accelerator steps whose mask was not the padding shape the block cache assumes.
QWEN4_EXP_CACHED_DECODE_MISMATCH = {}


def _qsa_pooled_blocks(n_tokens, start, ratio):
    """Complete blocks within the first `n_tokens` slots; pool only these (the SGLang #46125 trap)."""
    return torch.div(n_tokens - start, ratio, rounding_mode = "floor").clamp_min(0)


_ARANGE = {}


def _arange(n, device):
    """Cached torch.arange(n): no kernel launch per call."""
    have = _ARANGE.get(device)
    if have is None or have.shape[0] < n:
        have = _ARANGE[device] = torch.arange(max(n, 2 * (0 if have is None else have.shape[0]), 4096), device = device)
    return have[:n]


@torch.no_grad()
def _qsa_cached_select(indexer, layer, hidden_states, full_cos, full_sin, attention_mask, rope, rope_dtype):
    """Returns [b, q, budget + ratio - 1] slots without host sync; masks must show each query its
    visible slots (blocks pool over them); other masks: None before cache writes on host, else
    counted in QWEN4_EXP_CACHED_DECODE_MISMATCH and intersected so no hidden key is read."""
    import math
    batch, q_len = hidden_states.shape[:2]
    raw_cache = layer.indexer_keys
    filled = raw_cache.shape[1]
    total = filled + q_len
    ratio, dim, top_blocks = indexer.compress_ratio, indexer.index_head_dim, indexer.block_topk
    device = hidden_states.device

    visible = attention_mask[:, 0] if attention_mask.dtype == torch.bool else attention_mask[:, 0] == 0
    state = getattr(layer, "_unsloth_qsa_decode", None)
    # Any cache edit (crop, beam reorder, reset, offload) swaps the raw key tensor: rebuild from the raw keys.
    rebuild = state is None or state["raw"]() is not raw_cache or state["filled"] != filled
    # From the last query row: a real token, never a pad.
    last = visible[:, -1]
    seen = last if rebuild else torch.cat([state["seen"][:, :filled], last[:, filled:]], dim = -1)   # [b, total]
    rows = _arange(total, device)[filled:]                                                   # slot of each query
    slots = _arange(total, device)
    expected = seen[:, None, :] & (slots <= rows[:, None])                                     # [b, q, total]
    mismatch = (expected != visible).any()
    if device.type == "cpu" and bool(mismatch):
        return None

    cos, sin = full_cos[:, -q_len:, :], full_sin[:, -q_len:, :]
    if rope_dtype is not None:
        cos, sin = cos.to(rope_dtype), sin.to(rope_dtype)
    qk = indexer.index_qk_proj(hidden_states)
    index_q, token_k = torch.split(qk, [indexer.index_n_heads * dim, indexer.index_kv_heads * dim], dim = -1)
    index_q = indexer.q_layernorm(index_q.reshape(batch, q_len, -1, dim))
    index_q = rope(index_q, cos = cos, sin = sin, unsqueeze_dim = 2)
    raw_keys = layer.update_indexer(token_k.reshape(batch, q_len, -1, dim).squeeze(2))

    # order[:, i] = the i-th visible slot of the last row (entries past `count` are unused); seen = its slot set.
    if rebuild:
        blocks = None
        order = torch.where(last, slots, total + slots).sort(dim = -1).values.clamp_max(total - 1)
        count_before = last[:, :filled].sum(-1)
    else:
        order, seen_buffer, blocks, count_before = state["order"], state["seen"], state["blocks"], state["count"]
    if rebuild or order.shape[1] - 1 < total:
        # One spare column at the end takes every write of a hidden new slot; it is never read.
        width = -(-total // 1024) * 1024 + 1
        grown = torch.zeros((batch, width), dtype = torch.int64, device = device)
        kept = min(order.shape[1], width - 1)
        grown[:, :kept] = order[:, :kept]
        order = grown
        seen_buffer = torch.zeros((batch, width), dtype = torch.bool, device = device)
        seen_buffer[:, :filled] = seen[:, :filled]
    new_visible = last[:, filled:]                                                           # [b, q]
    row_count = count_before[:, None] + new_visible.cumsum(-1)                                 # [b, q] visible keys
    count = row_count[:, -1]
    if not rebuild:
        at = torch.where(new_visible, row_count - 1, order.shape[1] - 1)
        order.scatter_(1, at, rows.expand(batch, -1))
    seen_buffer[:, filled:total] = new_visible
    capacity = total // ratio
    if blocks is None or blocks.shape[1] - 1 < capacity:
        # One spare row at the end takes every write of a not-yet-complete block; it is never scored.
        grown = torch.zeros((batch, -(-capacity // 256) * 256 + 1, dim), dtype = torch.float32, device = device)
        if blocks is not None:
            grown[:, : blocks.shape[1] - 1] = blocks[:, :-1]
        blocks = grown
    spare = blocks.shape[1] - 1
    last_index = order.shape[1] - 2

    def slot_at(index):
        """Slot of the given visible indices ([b, ...]), clamped into range (unused entries are masked later)."""
        flat = index.reshape(batch, -1).clamp(0, last_index)
        return order.gather(1, flat).view(index.shape).clamp_max(total - 1)

    done_after = _qsa_pooled_blocks(count, 0, ratio)
    if rebuild:
        n_new = spare
        block_ids = _arange(n_new, device).expand(batch, -1)                                     # [b, n_new]
    else:
        n_new = q_len // ratio + 1
        block_ids = _qsa_pooled_blocks(count_before, 0, ratio)[:, None] + _arange(n_new, device)
    arange_r = _arange(ratio, device)
    token_slots = slot_at((block_ids * ratio)[..., None] + arange_r)                          # [b, n_new, ratio]
    first_slot = token_slots[..., 0]
    groups = raw_keys.gather(1, token_slots.view(batch, -1, 1).expand(-1, -1, dim)).view(batch, n_new, ratio, dim)
    pooled = indexer.k_layernorm(groups.float().mean(dim = 2).to(raw_keys.dtype))
    block_cos = full_cos.gather(1, first_slot[..., None].expand(-1, -1, full_cos.shape[-1]))
    block_sin = full_sin.gather(1, first_slot[..., None].expand(-1, -1, full_sin.shape[-1]))
    if rope_dtype is not None:
        block_cos, block_sin = block_cos.to(rope_dtype), block_sin.to(rope_dtype)
    pooled = rope(pooled.unsqueeze(2), cos = block_cos, sin = block_sin, unsqueeze_dim = 2).squeeze(2)
    write_at = torch.where(block_ids < done_after[:, None], block_ids, spare)
    blocks.scatter_(1, write_at[..., None].expand(-1, -1, dim), pooled.float())
    layer._unsloth_qsa_decode = {"raw": weakref.ref(raw_keys), "filled": total, "order": order, "seen": seen_buffer,
                                 "count": count, "blocks": blocks}

    # Score the complete blocks of each query row, as the reference: sum over index heads of relu(q . k) / sqrt(d).
    row_blocks = torch.div(row_count, ratio, rounding_mode = "floor")                          # [b, q]
    scores = torch.matmul(index_q.float(), blocks[:, None, :spare].transpose(-1, -2))         # [b, q, h, C]
    scores = torch.relu(scores).sum(dim = 2) / math.sqrt(dim)
    scores = scores.masked_fill(_arange(spare, device) >= row_blocks[..., None], float("-inf"))
    top = scores.topk(min(top_blocks, spare), dim = -1)
    chosen = slot_at((top.indices * ratio)[..., None] + arange_r)                             # [b, q, k, ratio]
    chosen = torch.where(torch.isfinite(top.values)[..., None], chosen, -1).flatten(2)
    tail_index = (row_blocks * ratio)[..., None] + arange_r[: ratio - 1]                       # [b, q, ratio - 1]
    tail = torch.where(tail_index < row_count[..., None], slot_at(tail_index), -1)
    selected = torch.cat([chosen, tail], dim = -1)                                             # [b, q, S]

    # Count steps whose mask is not each row's visible slots up to itself; never keep a hidden key.
    counter = QWEN4_EXP_CACHED_DECODE_MISMATCH.get(device)
    if counter is None:
        # Never an inference tensor: a later step under plain no_grad must still be able to add_ into it.
        with torch.inference_mode(False):
            counter = QWEN4_EXP_CACHED_DECODE_MISMATCH[device] = torch.zeros((), dtype = torch.int64, device = device)
    counter.add_(mismatch)
    return torch.where(visible.gather(-1, selected.clamp_min(0)) & (selected >= 0), selected, -1)


def _qwen4_exp_cached_decode(module, hidden_states, position_embeddings, attention_mask, past_key_values, kwargs):
    """QSA into a filled DynamicCache (decode/MTP), else None; assumes queries see their visible keys."""
    if not _cached_decode_enabled() or past_key_values is None:
        return None
    output_attentions = kwargs.get("output_attentions")
    if output_attentions is None:
        output_attentions = getattr(module.config, "output_attentions", False)
    if output_attentions or (module.training and module.attention_dropout):
        return None
    # Dynamic / longrope RoPE re-rotate past positions: cached block keys would be stale.
    rope_type = (getattr(module.config, "rope_parameters", None) or {}).get("rope_type", "default")
    if "dynamic" in str(rope_type) or rope_type == "longrope":
        return None
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.dim() != 4 or attention_mask.shape[1] != 1:
        return None
    indexer = module.indexer
    batch, q_len = hidden_states.shape[:2]
    if q_len > _CACHED_DECODE_MAX_QUERY:
        return None
    layers = getattr(past_key_values, "layers", None)
    try:
        from transformers.cache_utils import DynamicIndexedLayer
        layer = layers[module.layer_idx]
    except Exception:
        return None
    if not isinstance(layer, DynamicIndexedLayer) or not getattr(layer, "is_indexer_initialized", False):
        return None
    raw_cache = layer.indexer_keys
    keys = getattr(layer, "keys", None)
    if not isinstance(raw_cache, torch.Tensor) or raw_cache.dim() != 3 or not isinstance(keys, torch.Tensor):
        return None
    filled = raw_cache.shape[1]
    total = filled + q_len
    ratio = indexer.compress_ratio
    # Within the budget the patched indexer is already dense and loop-free.
    if (filled == 0 or keys.dim() != 4 or keys.shape[-2] != filled or raw_cache.shape[0] != batch
            or attention_mask.shape[-1] != total or attention_mask.shape[-2] != q_len
            or total < max(indexer.token_budget + ratio, _cached_decode_min_context())):
        return None
    full_cos, full_sin = position_embeddings
    if full_cos.dim() != 3 or full_cos.shape[-2] != total:
        return None
    # Half activations take half RoPE tables, as qwen4_exp_attention_forward does.
    rope_dtype = None
    if hidden_states.dtype in (torch.float16, torch.bfloat16) and full_cos.dtype != hidden_states.dtype:
        rope_dtype = hidden_states.dtype
    import sys
    rope = getattr(sys.modules.get(type(module).__module__), "apply_rotary_pos_emb", None)
    if rope is None:   # a subclass defined elsewhere
        from transformers.models.qwen4_exp import modeling_qwen4_exp
        rope = modeling_qwen4_exp.apply_rotary_pos_emb
    cos, sin = full_cos[:, -q_len:, :], full_sin[:, -q_len:, :]
    if rope_dtype is not None:
        cos, sin = cos.to(rope_dtype), sin.to(rope_dtype)
    selected = _qsa_cached_select(indexer, layer, hidden_states, full_cos, full_sin, attention_mask, rope, rope_dtype)
    if selected is None:   # a host mask the block cache cannot serve: the reference, nothing written yet
        return None
    if _QSA_DECODE_TRACE is not None:
        _QSA_DECODE_TRACE.append((module.layer_idx, selected))

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, module.head_dim)
    query_states, gate = torch.chunk(module.q_proj(hidden_states).view(*input_shape, -1, module.head_dim * 2), 2, dim=-1)
    gate = gate.reshape(*input_shape, -1)
    query_states = module.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = module.k_norm(module.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = module.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    query_states, key_states = rope(query_states, key_states, cos, sin)
    key_states, value_states = past_key_values.update(key_states, value_states, module.layer_idx)
    n_kv, width = key_states.shape[1], selected.shape[-1]
    n_q, head_dim, v_dim = query_states.shape[1], key_states.shape[-1], value_states.shape[-1]
    groups_per_kv = n_q // n_kv
    flat = selected.clamp_min(0).reshape(batch, 1, q_len * width, 1)
    k_rows = key_states.gather(2, flat.expand(-1, n_kv, -1, head_dim))
    v_rows = value_states.gather(2, flat.expand(-1, n_kv, -1, v_dim))
    k_rows = k_rows.view(batch, n_kv, q_len, width, head_dim).transpose(1, 2).reshape(batch * q_len, n_kv, width, head_dim)
    v_rows = v_rows.view(batch, n_kv, q_len, width, v_dim).transpose(1, 2).reshape(batch * q_len, n_kv, width, v_dim)
    # repeat_kv: fold query-head groups into the query length.
    query_rows = query_states.reshape(batch, n_kv, groups_per_kv, q_len, head_dim).permute(0, 3, 1, 2, 4)
    query_rows = query_rows.reshape(batch * q_len, n_kv, groups_per_kv, head_dim).to(k_rows.dtype)
    attn_mask = (selected >= 0).reshape(batch * q_len, 1, 1, width)
    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query_rows, k_rows, v_rows, attn_mask = attn_mask, scale = module.scaling,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = (attn_output * torch.sigmoid(gate)).to(value_states.dtype)
    return module.o_proj(attn_output), None


# Test hook: a list receives (layer_idx, selected token slots [b, q, S]) per cached-decode call.
_QSA_DECODE_TRACE = None


def qwen4_exp_attention_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
    # Compiler copies this source into its cache: use only `torch`, `self`, the arguments, the lazy import.
    from unsloth_zoo.temporary_patches.qwen4_exp import (
        _qwen4_exp_sparse_attention, _reference_attention_forward, QWEN4_EXP_SPARSE_STATS,
    )
    cache = kwargs.pop("cache", None)
    if past_key_values is None:
        past_key_values = cache
    out = _qwen4_exp_sparse_attention(self, hidden_states, position_embeddings, attention_mask, past_key_values, kwargs)
    if out is not None:
        if not torch.compiler.is_compiling():
            QWEN4_EXP_SPARSE_STATS["sparse"] += 1
        return out
    if past_key_values is not None and not torch.compiler.is_compiling():
        from unsloth_zoo.temporary_patches.qwen4_exp import _qwen4_exp_cached_decode
        out = _qwen4_exp_cached_decode(self, hidden_states, position_embeddings, attention_mask, past_key_values,
                                       kwargs)
        if out is not None:
            QWEN4_EXP_SPARSE_STATS["cached_decode"] += 1
            return out
    if not torch.compiler.is_compiling():
        QWEN4_EXP_SPARSE_STATS["reference"] += 1
    # fp32 RoPE tables promote Q/K, not V, on half projections; compiler skips this; cast here.
    if (
        hidden_states.dtype in (torch.float16, torch.bfloat16)
        and isinstance(position_embeddings, (tuple, list))
        and len(position_embeddings) == 2
        and position_embeddings[0].dtype != hidden_states.dtype
    ):
        position_embeddings = tuple(x.to(hidden_states.dtype) for x in position_embeddings)
    return _reference_attention_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values, **kwargs)


def _attention_forward_mirrored(function):
    """The sparse path re-implements q/k/v/gate/o_proj from transformers 5.22 / 5.23: patch only that code."""
    import inspect
    try:
        source = inspect.getsource(function)
    except (OSError, TypeError):
        return False
    markers = ("self.indexer(", "torch.chunk(", "self.head_dim * 2", "self.q_norm(", "self.k_norm(",
               "apply_rotary_pos_emb(query_states, key_states, cos, sin)", "torch.sigmoid(gate)", "self.o_proj(")
    return all(m in source for m in markers)


_reference_ple_forward = None
_reference_qwen4_moe_ple_forward = None


def qwen4_exp_ple_layer_forward(self, hidden_states, input_ids, past_key_values, conv_mask=None, **kwargs):
    # transformers >= 5.25 passes decoder kwargs (output_router_logits, ...); older versions pass none.
    # Compiler copies this source into its cache: use only `torch`, `self`, the arguments, the lazy import.
    from unsloth_zoo.temporary_patches.qwen4_exp import _reference_ple_forward, _reference_qwen4_moe_ple_forward
    if type(self).__name__.startswith("Qwen4Moe"):
        _reference_ple_forward = _reference_qwen4_moe_ple_forward
    # Keep residual half: fp32 gate sum under autocast would promote it and later MoE inputs
    device_type = hidden_states.device.type
    # is_autocast_available graph-breaks on torch <= 2.11; a traced device has autocast.
    if (
        hidden_states.dtype in (torch.bfloat16, torch.float16)
        and (torch.compiler.is_compiling() or torch.amp.is_autocast_available(device_type))
        and torch.is_autocast_enabled(device_type)
    ):
        with torch.autocast(device_type, enabled=False):
            output = _reference_ple_forward(self, hidden_states, input_ids, past_key_values, conv_mask=conv_mask, **kwargs)
    else:
        output = _reference_ple_forward(self, hidden_states, input_ids, past_key_values, conv_mask=conv_mask, **kwargs)
    return output.to(hidden_states.dtype)


def _without_unset_kernel_funcs(forward):
    """transformers >= 5.26 wraps the PLE layer in kernels' `use_kernelized_func`: its forward reads the instance's
    `_kernel_funcs`, which only the decorated class's __init__ sets. Unsloth's compiler strips that decorator from its
    copy of the class, so those instances have none: call the forward it wraps for them (stock functions, as an
    undecorated class would run)."""
    import functools
    inner = getattr(forward, "__wrapped__", None)
    code = getattr(forward, "__code__", None)
    filename = str(getattr(code, "co_filename", "")).replace("\\", "/")
    if inner is None or "/kernels/" not in filename or "_kernel_funcs" not in getattr(code, "co_names", ()):
        return forward

    @functools.wraps(forward)
    def reference(self, *args, **kwargs):
        if "_kernel_funcs" in self.__dict__:
            return forward(self, *args, **kwargs)
        return inner(self, *args, **kwargs)

    return reference


def _is_transformers_indexer_forward(function):
    """By code file: the compiled copy keeps transformers' ``__module__``; read through 5.24's ``deprecate_kwarg`` wrapper."""
    import inspect
    try:
        function = inspect.unwrap(function)
    except ValueError:
        pass
    code = getattr(function, "__code__", None)
    filename = str(getattr(code, "co_filename", "")).replace("\\", "/")
    return any(f"/transformers/models/{family}/" in filename for family in ("qwen4_exp", "qwen4_moe", "qwen4"))


def _reference_returns_float_mask(function):
    """True when the reference turns its boolean selection into an additive mask for a float input mask."""
    import inspect
    try:
        source = inspect.getsource(function)
    except (OSError, TypeError):
        return True
    return "is_floating_point()" in source


def _make_fast_indexer_forward(original_forward):
    """Test hook: bind `original_forward` as the long-context reference."""
    global _reference_qsa_forward, _qsa_returns_float_mask
    if original_forward not in (qwen4_exp_qsa_indexer_forward, qwen4_exp_qsa_indexer_forward_guarded):
        _reference_qsa_forward = original_forward
        _qsa_returns_float_mask = _reference_returns_float_mask(original_forward)
    return qwen4_exp_qsa_indexer_forward


# The FP8 checkpoint (Qwen3.8-Flash-Next-FP8) adds the table's per-tensor weight_scale, read by the store.
_NGRAM_UNEXPECTED = r"ple_embedding\.ngram_embedding\.((shard_\d+\.)?weight|weight_scale)"


def _ngram_table_wanted(num_embeddings, embedding_dim, dtype):
    from unsloth_zoo.frozen_table_store import resolve_frozen_table_mode
    nbytes = int(num_embeddings) * int(embedding_dim) * torch.empty((), dtype=dtype).element_size()
    mode = os.environ.get("UNSLOTH_FROZEN_TABLE", "auto").strip().lower()
    if os.environ.get("UNSLOTH_ENABLE_FULL_FINETUNING", "0") == "1":
        # Full finetune: auto keeps the table trainable; explicit disk/ram wins and freezes it
        if mode not in ("disk", "ram"):
            return False
        logger.warning(f"Unsloth: UNSLOTH_FROZEN_TABLE={mode} keeps the Qwen4Exp n-gram table frozen during full "
                       "finetuning; set UNSLOTH_FROZEN_TABLE=gpu to train it.")
    return resolve_frozen_table_mode(nbytes) != "gpu"


def _ple_dynamic_conv_enabled():
    return os.environ.get("UNSLOTH_QWEN4_EXP_PLE_DYNAMIC_CONV", "1") != "0"


def dilated_depthwise_conv1d(x, weight, bias, dilation):
    """Depthwise Conv1d (no padding, stride 1) as shifted multiply-adds, accumulated in at least float32."""
    dtype = x.dtype
    if torch.is_autocast_enabled(x.device.type):
        dtype = torch.get_autocast_dtype(x.device.type)
    taps = weight.shape[-1]
    length = x.shape[-1] - (taps - 1) * dilation
    acc = torch.promote_types(dtype, torch.float32)
    xf = x.to(dtype).to(acc)
    w = weight.to(dtype).to(acc)
    out = xf[:, :, 0:length] * w[:, 0, 0, None]
    for j in range(1, taps):
        out = out + xf[:, :, j * dilation : j * dilation + length] * w[:, 0, j, None]
    if bias is not None:
        out = out + bias.to(dtype).to(acc)[:, None]
    return out.to(dtype)


class UnslothDilatedDepthwiseConv1d(torch.nn.Conv1d):
    """Inductor's conv backward pins the sequence length (a recompile per length); traced, use multiply-adds."""

    def forward(self, input):
        if (
            torch.compiler.is_compiling()
            and input.dim() == 3
            and self.padding_mode == "zeros"
            and tuple(self.padding) == (0,)
            and tuple(self.stride) == (1,)
            and self.groups == self.in_channels == self.out_channels
            and self.weight.shape[1] == 1
        ):
            return dilated_depthwise_conv1d(input, self.weight, self.bias, self.dilation[0])
        return super().forward(input)


def patch_qwen4_exp_ple_dynamic_conv(modeling=None, prefix="Qwen4Exp"):
    """Patches __init__, not _short_conv: Unsloth's compiler rebinds methods from its cache but keeps __init__."""
    if modeling is None:
        import transformers.models.qwen4_exp.modeling_qwen4_exp as modeling
    ple_cls = getattr(modeling, f"{prefix}TextPLELayer", None)
    if ple_cls is None:
        return False
    if getattr(ple_cls.__init__, "_unsloth_ple_dynamic_conv", False):
        return True
    original_init = ple_cls.__init__

    def __init__(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        conv = getattr(self, "conv1d", None)
        if type(conv) is torch.nn.Conv1d and _ple_dynamic_conv_enabled():
            conv.__class__ = UnslothDilatedDepthwiseConv1d

    __init__._unsloth_ple_dynamic_conv = True
    __init__.__wrapped__ = original_init
    ple_cls.__init__ = __init__
    return True


class _NgramIds:
    """input_ids (CPU) -> the n-gram table rows they look up, as TextNGramEmbedding.forward hashes them. Used to read rows
    ahead; ``packed_seq_lengths`` are the documents of one packed row, each hashed as if it stood alone."""

    @classmethod
    def of(cls, module):
        try:
            self = cls()
            self.eos = int(module.eos_token_id)
            self.size, self.heads = int(module.ngram_size), int(module.heads_per_ngram)
            self.vocab = [int(n) for n in module.head_vocab_sizes]
            self.offsets = [int(n) for n in module.head_offsets]
            build = getattr(sys.modules[type(module).__module__], "_build_layer_multipliers")
            with torch.device("cpu"):
                self.multipliers = [int(m) for m in build(
                    module.unigram_vocab_size, module.ngram_size, module.ple_layer_index, module.seed)]
            return self
        except Exception as e:
            logger.info(f"Unsloth: n-gram rows are not read ahead ({type(e).__name__}: {e})")
            return None

    def __call__(self, input_ids, packed_seq_lengths=None):
        ids = input_ids.long()
        shifted, ended = [ids], torch.zeros_like(ids, dtype=torch.bool)
        place = None  # of each token in its document
        if packed_seq_lengths is not None and ids.shape[0] == 1:
            starts = torch.tensor(packed_seq_lengths, dtype=torch.long).cumsum(0)
            place = torch.arange(ids.shape[1])
            first = torch.zeros_like(place)
            starts = starts[starts < ids.shape[1]]
            first[starts] = starts
            place = place - first.cummax(0).values
        for shift in range(1, self.size):
            previous = torch.nn.functional.pad(ids, (shift, 0), value=self.eos)[:, :ids.shape[1]]
            ended = ended | (previous == self.eos)  # nothing before an end of text counts
            if place is not None:
                ended = ended | (place < shift)
            shifted.append(torch.where(ended, self.eos, previous))
        mixed, rows = shifted[0] * self.multipliers[0], []
        for n in range(1, self.size):
            mixed = mixed ^ (shifted[n] * self.multipliers[n])
            for head in range((n - 1) * self.heads, n * self.heads):
                rows.append(torch.remainder(mixed, self.vocab[head]) + self.offsets[head])
        return torch.stack(rows, dim=-1)


def patch_qwen4_exp_frozen_table(modeling=None, prefix="Qwen4Exp"):
    """Build the PLE n-gram table as a parameter-free UnslothFrozenTableEmbedding, so the load never reads
    (or concatenates on CPU) the 128 ``ngram_embedding.shard_*`` tensors; they are bound from the checkpoint
    files right after the load. UNSLOTH_FROZEN_TABLE=gpu (or auto on a small table) keeps the upstream path."""
    if modeling is None:
        import transformers.models.qwen4_exp.modeling_qwen4_exp as modeling
    from unsloth_zoo.frozen_table_store import (
        SCALED_TABLE_MARK, UnslothFrozenTableEmbedding, install_frozen_table_load_hook,
    )

    ngram_cls = getattr(modeling, f"{prefix}TextNGramEmbedding", None)
    family = "qwen4_moe" if prefix == "Qwen4Moe" else "qwen4_exp"
    if ngram_cls is None:
        return False
    # The load hook first: a constructor patch without it would leave tables nothing binds.
    if not install_frozen_table_load_hook():
        raise RuntimeError("Unsloth: could not install the frozen table load hook for Qwen4Exp.")
    if not getattr(ngram_cls.__init__, "_unsloth_frozen_table", False):
        original_init = ngram_cls.__init__

        def __init__(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            emb = getattr(self, "ngram_embedding", None)
            # Only a checkpoint load (meta init); from_config keeps a real, trainable-shaped table.
            if type(emb) is not torch.nn.Embedding or not emb.weight.is_meta:
                return
            if not _ngram_table_wanted(emb.num_embeddings, emb.embedding_dim, emb.weight.dtype):
                setattr(emb, SCALED_TABLE_MARK, True)  # the load hook applies an fp8 checkpoint's weight_scale
            else:
                self.ngram_embedding = UnslothFrozenTableEmbedding(
                    emb.num_embeddings, emb.embedding_dim, dtype=emb.weight.dtype,
                    table_name=f"{family} ple layer {getattr(self, 'layer_idx', '?')}",
                )
                self.ngram_embedding._unsloth_ids_of_tokens = _NgramIds.of(self)

        __init__._unsloth_frozen_table = True
        __init__.__wrapped__ = original_init
        ngram_cls.__init__ = __init__

    # The shard keys now match no parameter: transformers files them as unexpected without reading them.
    from transformers.modeling_utils import PreTrainedModel
    for obj in vars(modeling).values():
        if isinstance(obj, type) and issubclass(obj, PreTrainedModel) and (
            "_keys_to_ignore_on_load_unexpected" in obj.__dict__ or obj.__name__ == f"{prefix}PreTrainedModel"
        ):
            current = list(obj.__dict__.get("_keys_to_ignore_on_load_unexpected") or [])
            if _NGRAM_UNEXPECTED not in current:
                obj._keys_to_ignore_on_load_unexpected = current + [_NGRAM_UNEXPECTED]
    return True


def patch_qwen4_exp():
    # qwen4_moe and dense qwen4 copy qwen4_exp's top-k QSA attention under their own names, not as subclasses.
    for load, prefix in ((_qwen4_exp_modeling, "Qwen4Exp"), (_qwen4_moe_modeling, "Qwen4Moe"), (_qwen4_modeling, "Qwen4")):
        try:
            modeling = load()
        except Exception:
            continue
        _patch_qwen4_family(modeling, prefix)


def _qwen4_exp_modeling():
    import transformers.models.qwen4_exp.modeling_qwen4_exp as modeling
    return modeling


def _qwen4_moe_modeling():
    import transformers.models.qwen4_moe.modeling_qwen4_moe as modeling
    return modeling


def _qwen4_modeling():
    import transformers.models.qwen4.modeling_qwen4 as modeling
    return modeling


def _patch_qwen4_family(modeling, prefix):
    table_mode = os.environ.get("UNSLOTH_FROZEN_TABLE", "auto").strip().lower()
    table_error = None
    try:  # "gpu" builds the ordinary embedding too, but an fp8 checkpoint's weight_scale has to be applied to it
        patch_qwen4_exp_frozen_table(modeling, prefix)
    except Exception as e:
        table_error = e
        logger.warning(f"Unsloth: {prefix} frozen n-gram table patch failed ({e}); the table will load into RAM.")
    try:
        _patch_qwen4_exp_rest(modeling, prefix)
    finally:
        # Without the patch the 102 GB table is concatenated in host RAM: an explicit disk / ram request must not
        # silently become that. Raised after the other Qwen4Exp patches are in.
        if table_error is not None and table_mode in ("disk", "ram"):
            raise RuntimeError(
                f"Unsloth: UNSLOTH_FROZEN_TABLE={table_mode} but the {prefix} n-gram table patch failed: {table_error}"
            ) from table_error


def _indexer_selects_topk(modeling):
    """transformers >= 5.26: the QSA indexer returns top-k block indices for `build_attention_mask_from_topk`, over a
    compressed-key cache, not the selection mask the fast indexer and sparse attention paths re-implement."""
    return hasattr(modeling, "select_compression_indices")


# Within budget, unpadded, unpacked and uncached, the indexer selects exactly the causal prefix, so SDPA may take
# is_causal instead of the dense [b, 1, s, s] mask, which rules out flash/cuDNN (2048 tokens: 6.1 vs 0.77 ms per layer).
_QSA_DENSE_KWARG = "unsloth_qsa_dense_causal"
QWEN4_QSA_DENSE_STATS = {"dense": 0, "masked": 0, "sdpa_unmasked": 0}
_QSA_DENSE_BACKENDS = {}


def _qsa_dense_causal_mode():
    value = os.environ.get("UNSLOTH_QWEN4_QSA_DENSE_CAUSAL", "1").strip().lower()
    return "0" if value in ("0", "false", "off", "no") else ("force" if value == "force" else "1")


def _sdpa_flags():
    b = torch.backends.cuda
    return tuple(bool(getattr(b, n)()) for n in ("flash_sdp_enabled", "cudnn_sdp_enabled", "mem_efficient_sdp_enabled")
                 if hasattr(b, n))


def _qsa_dense_backend_ok(config, device, dtype, dropout = 0.0):
    """True if a fused SDPA kernel takes an unmasked causal call at this layout; probe errors (e.g. OOM) are not cached."""
    if device.type != "cuda" or getattr(torch.version, "hip", None) or dtype not in (torch.float16, torch.bfloat16):
        return False
    try:
        hq, hk = int(config.num_attention_heads), int(config.num_key_value_heads)
        hd = int(getattr(config, "head_dim", None) or config.hidden_size // hq)
    except Exception:
        return False
    dropout = float(dropout or 0.0)
    grad = torch.is_grad_enabled()
    key = (device.index, dtype, hq, hk, hd, dropout > 0, _sdpa_flags(), grad, torch.are_deterministic_algorithms_enabled())
    ok = _QSA_DENSE_BACKENDS.get(key)
    if ok is None:
        try:
            with torch.cuda.device(device):
                q = torch.empty((1, hq, 16, hd), device = device, dtype = dtype, requires_grad = grad)
                kv = torch.empty((1, hk, 16, hd), device = device, dtype = dtype, requires_grad = grad)
                params = torch.backends.cuda.SDPAParams(q, kv, kv, None, dropout, True, hq != hk)
                flags = dict(zip(("flash", "cudnn", "efficient"), _sdpa_flags()))
                ok = any(
                    flags.get(name, True) and bool(getattr(torch.backends.cuda, f"can_use_{name}_attention")(params, False))
                    for name in ("flash", "cudnn", "efficient")
                    if hasattr(torch.backends.cuda, f"can_use_{name}_attention")
                )
        except Exception:
            return False
        _QSA_DENSE_BACKENDS[key] = ok
    return ok


def _attention_layers(model):
    for layer in getattr(model, "layers", None) or ():
        attn = getattr(layer, "self_attn", None)
        if attn is not None and getattr(attn, "indexer", None) is not None:
            yield attn


def _layer_device(attn, weight):
    """Where the layer runs. The int8 / FP8 LoRA bases keep q_proj's 16-bit weight in host RAM: ask the others then."""
    device = getattr(weight, "device", None)
    if device is not None and device.type == "cpu":
        device = next((p.device for p in attn.parameters() if p.device.type == "cuda"), device)
    return device


def _layers_dense_ok(model, mode, fallback_dtype):
    budget = None
    for attn in _attention_layers(model):
        b = getattr(attn.indexer, "token_budget", None)
        if type(b) is not int or getattr(attn, "is_causal", True) is not True:
            return 0
        budget = b if budget is None else min(budget, b)
        if mode != "force":
            weight = getattr(getattr(attn, "q_proj", None), "weight", None)
            device = _layer_device(attn, weight)
            dtype = fallback_dtype or getattr(weight, "dtype", None)
            if dtype not in (torch.float16, torch.bfloat16):
                # Packed 4-bit / quantized q_proj (uint8 storage): queries come out in the hidden-state dtype.
                dtype = getattr(getattr(getattr(model, "embed_tokens", None), "weight", None), "dtype", dtype)
            dropout = attn.attention_dropout if attn.training else 0.0
            if device is None or not _qsa_dense_backend_ok(attn.config, device, dtype, dropout):
                return 0
    return budget or 0


def _tracing(tensor):
    if torch.compiler.is_compiling():
        return True
    try:
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return True
    except Exception:
        return True
    try:
        from torch._subclasses.fake_tensor import is_fake
        return is_fake(tensor)
    except Exception:
        return False


def _qsa_dense_causal(config, tokens, attention_mask, cache, use_cache, kwargs, model = None):
    """True when the stock indexer selects exactly the causal prefix, so SDPA may take is_causal for this call."""
    mode = _qsa_dense_causal_mode()
    if mode == "0" or getattr(config, "_attn_implementation", None) != "sdpa":
        return False
    if not isinstance(tokens, torch.Tensor) or tokens.dim() < 2:
        return False
    seq = tokens.shape[1]
    if not isinstance(seq, int) or seq <= 1:
        return False
    if cache is not None or (use_cache if use_cache is not None else getattr(config, "use_cache", False)):
        return False   # the indexer fills the cache's compressed keys
    if kwargs.get("is_causal", True) is not True or kwargs.get("output_attentions") or any(
        kwargs.get(k) is not None for k in ("cu_seq_lens_q", "cu_seq_lens_k", "packed_seq_lengths")
    ):
        return False
    dtype = None
    if tokens.is_floating_point():
        dtype = tokens.dtype
    elif torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
    if model is not None:
        budget = _layers_dense_ok(model, mode, dtype)
    else:
        budget = getattr(config, "indexer_budget", None)
        if type(budget) is not int:
            return False
        if mode != "force":
            dtype = dtype or getattr(config, "dtype", None)
            if isinstance(dtype, str):
                dtype = getattr(torch, dtype, None)
            if not _qsa_dense_backend_ok(config, tokens.device, dtype):
                return False
    if not budget or seq > budget:
        return False
    if attention_mask is not None:
        if not isinstance(attention_mask, torch.Tensor) or attention_mask.dim() != 2 or attention_mask.shape[-1] != seq:
            return False
        if _tracing(attention_mask) or not bool(attention_mask.all()):
            return False
    return True


def _make_qsa_dense_text_model_forward(original):
    import functools

    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        if _QSA_DENSE_KWARG not in kwargs and len(args) <= 1 and not torch.compiler.is_compiling():
            tokens = args[0] if args else kwargs.get("input_ids")
            if tokens is None:
                tokens = kwargs.get("inputs_embeds")
            cache = kwargs.get("cache", kwargs.get("past_key_values"))
            dense = _qsa_dense_causal(self.config, tokens, kwargs.get("attention_mask"), cache,
                                      kwargs.get("use_cache"), kwargs, model = self)
            QWEN4_QSA_DENSE_STATS["dense" if dense else "masked"] += 1
            if dense:
                kwargs[_QSA_DENSE_KWARG] = True
        return original(self, *args, **kwargs)

    forward._unsloth_qsa_dense = True
    return forward


def _make_qsa_dense_sdpa(original):
    import functools

    @functools.wraps(original)
    def sdpa_attention_forward(module, query, key, value, attention_mask, *args, **kwargs):
        if (
            kwargs.pop(_QSA_DENSE_KWARG, None) is True and attention_mask is not None
            and kwargs.get("is_causal", None) is not False and getattr(module, "is_causal", True) is True
        ):
            attention_mask = None
            if not torch.compiler.is_compiling():
                QWEN4_QSA_DENSE_STATS["sdpa_unmasked"] += 1
        return original(module, query, key, value, attention_mask, *args, **kwargs)

    sdpa_attention_forward._unsloth_qsa_dense = True
    return sdpa_attention_forward


def patch_qwen4_qsa_dense_sdpa():
    """Wrap the "sdpa" entry where it resolves (local override, else global), once, underneath any later Unsloth router."""
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, AttentionInterface
    except Exception:
        return False
    local = getattr(ALL_ATTENTION_FUNCTIONS, "_local_mapping", {})
    if "sdpa" in local:
        current = local["sdpa"]
        if not getattr(current, "_unsloth_qsa_dense", False):
            local["sdpa"] = _make_qsa_dense_sdpa(current)
        return True
    mapping = getattr(AttentionInterface, "_global_mapping", None)
    if not isinstance(mapping, dict) or "sdpa" not in mapping:
        return False
    if not getattr(mapping["sdpa"], "_unsloth_qsa_dense", False):
        mapping["sdpa"] = _make_qsa_dense_sdpa(mapping["sdpa"])
    return True


def _sdpa_unwraps_to_dense(function):
    seen = 0
    while function is not None and seen < 32:
        if getattr(function, "_unsloth_qsa_dense", False):
            return True
        function = getattr(function, "__wrapped__", None) or getattr(function, "_unsloth_original", None)
        seen += 1
    return False


def patch_qwen4_qsa_dense_causal(modeling, prefix):
    """Install the text-model flag and SDPA hook on a top-k QSA family; False if either is missing (flag alone is a no-op)."""
    text_cls = getattr(modeling, f"{prefix}TextModel", None)
    if text_cls is None or getattr(modeling, f"{prefix}TextQSAIndexer", None) is None or not _indexer_selects_topk(modeling):
        return False
    if not patch_qwen4_qsa_dense_sdpa():
        return False
    if not getattr(text_cls.forward, "_unsloth_qsa_dense", False):
        text_cls.forward = _make_qsa_dense_text_model_forward(text_cls.forward)
    return True


# transformers >= 5.26 top-k QSA: stock holds fp32 indexer scores [b, s, heads, s / ratio] plus a dense [b, 1, s, s]
# mask per layer. Score in query blocks, attend over the selected keys where sparse_gqa_attn has a kernel.
# Kill switches UNSLOTH_QWEN4_QSA_CHUNKED=0 / UNSLOTH_QWEN4_QSA_TOPK_SPARSE=0.
_TOPK_SCORE_BYTES = 256 << 20
_TOPK_REFERENCE = {}
_TOPK_MODELING = {}


def _topk_reference(module, kind):
    for cls in type(module).__mro__:
        function = _TOPK_REFERENCE.get((cls.__name__, kind))
        if function is not None:
            return function
    raise RuntimeError(f"Unsloth: no stock {kind} forward recorded for {type(module).__name__}")


def _topk_modeling(module):
    """Modeling module, recorded at patch time: torch 2.15 gives a compiled forward its decorator's `__module__`."""
    for cls in type(module).__mro__:
        if cls.__name__ in _TOPK_MODELING:
            return _TOPK_MODELING[cls.__name__]
    return None


QWEN4_QSA_TOPK_STATS = {"chunked": 0, "sparse": 0, "reference": 0}


def _qsa_chunked_enabled():
    return os.environ.get("UNSLOTH_QWEN4_QSA_CHUNKED", "1") != "0"


def _qsa_topk_sparse_enabled():
    return os.environ.get("UNSLOTH_QWEN4_QSA_TOPK_SPARSE", "1") != "0"


def _qsa_topk_rows(batch, seq, heads, groups):
    """Query rows per scoring block; 0 = fits the budget, stock path."""
    if not _qsa_chunked_enabled():
        return 0
    per_row = max(1, batch * heads * groups * 4)
    if seq * per_row <= _TOPK_SCORE_BYTES:
        return 0
    return max(64, _TOPK_SCORE_BYTES // per_row)


@torch.compiler.disable
@torch.no_grad()
def _qsa_topk_select_rows(q, k, attention_mask, budget, group_size, head_dim, rows, select_topk_indices):
    """Full-length cummax for packed sequence starts; Dynamo-disabled: row-block tracing recompiles per new length."""
    import math
    attention_mask = torch.atleast_2d(attention_mask)
    seq = q.shape[1]
    counts = attention_mask[:, -(seq + 1):, None]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
    sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
    first_group = sequence_starts // group_size
    complete_groups = query_counts // group_size
    candidates = torch.arange(k.shape[1], device=q.device)
    offsets = torch.arange(group_size, device=q.device)
    group_budget = budget // group_size
    # einsum, not matmul with k as [B, 1, D, G]: for B > 1 that broadcast copies the keys once per query row.
    key = k.float()
    scale = math.sqrt(head_dim)
    out = []
    for start in range(0, seq, rows):
        stop = min(seq, start + rows)
        scores = torch.einsum("bqhd,bkd->bqhk", q[:, start:stop].float(), key)
        scores = scores.relu().sum(dim=-2) / scale
        invalid = (candidates < first_group[:, start:stop]) | (candidates >= complete_groups[:, start:stop])
        scores = scores.masked_fill(invalid, float("-inf"))
        groups = select_topk_indices(scores, group_budget)
        del scores
        indices = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
        if indices.shape[-1] < budget:
            indices = torch.nn.functional.pad(indices, (0, budget - indices.shape[-1]), value=-1)
        tail = complete_groups[:, start:stop] * group_size + offsets[:-1]
        indices = torch.cat((indices, tail.masked_fill(tail >= query_counts[:, start:stop], -1)), dim=-1)
        out.append(
            torch.searchsorted(attention_mask, indices.flatten(1), right=True, out_int32=True).reshape_as(indices)
            - 1
            + attention_mask[0, 0]
        )
    return torch.cat(out, dim=1)


_TOPK_COMPILED_INDEXER = {}
QWEN4_QSA_INDEXER_COMPILE_STATS = {"compiled": 0, "eager": 0}


def _topk_compiled_indexer(module, reference):
    """Stock indexer forward compiled with the options of the family's Unsloth compiled module, if one exists.

    The compiler emits the patched forward uncompiled, so calls handed back to the stock forward ran eagerly.
    UNSLOTH_QWEN4_QSA_COMPILED_INDEXER=0 or UNSLOTH_COMPILE_DISABLE disables."""
    # An outer compile already traces the stock forward.
    if torch.compiler.is_compiling():
        return reference
    # Named from the reference, not the instance: block compile can leave the stock class in place.
    family = str(getattr(reference, "__module__", "")).split(".")
    owner = f"unsloth_compiled_module_{family[-2]}" if len(family) >= 2 else ""
    compiled_module = sys.modules.get(owner)
    options = getattr(compiled_module, "torch_compile_options", None)
    off = ("0", "false", "off", "no")
    if (
        not isinstance(options, dict)
        or os.environ.get("UNSLOTH_QWEN4_QSA_COMPILED_INDEXER", "1").strip().lower() in off
        or os.environ.get("UNSLOTH_COMPILE_DISABLE", "0") in ("1", "partial")
    ):
        QWEN4_QSA_INDEXER_COMPILE_STATS["eager"] += 1
        return reference
    key = (reference, compiled_module)
    compiled = _TOPK_COMPILED_INDEXER.get(key)
    if compiled is None:
        # unsloth_compile_transformers(disable=True) still builds the module but rebinds no forward from it.
        modeling = sys.modules.get(reference.__module__)
        cache_file = getattr(compiled_module, "__file__", None)
        installed = modeling is not None and cache_file is not None and any(
            getattr(getattr(inspect.unwrap(vars(value)["forward"]), "__code__", None), "co_filename", None) == cache_file
            for value in list(vars(modeling).values())
            if isinstance(value, type) and callable(vars(value).get("forward"))
        )
        compiled = reference
        if installed:
            from .utils import torch_compile_with_fallback
            compiled = torch_compile_with_fallback(fullgraph = False, dynamic = True, options = options)(reference)
        _TOPK_COMPILED_INDEXER[key] = compiled
    QWEN4_QSA_INDEXER_COMPILE_STATS["eager" if compiled is reference else "compiled"] += 1
    return compiled


def qwen4_topk_indexer_forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
    # Compiler copies this source into its cache: use only `torch`, `self`, the arguments, the lazy imports.
    from unsloth_zoo.temporary_patches.qwen4_exp import (
        _topk_reference, _topk_modeling, _qsa_topk_rows, _qsa_topk_select_rows, QWEN4_QSA_TOPK_STATS,
        _topk_compiled_indexer,
    )
    reference = _topk_reference(self, "indexer")
    batch_size, seq_length, _ = hidden_states.shape
    groups_total = -(-seq_length // self.compress_ratio)
    rows = 0 if cache is not None else _qsa_topk_rows(batch_size, seq_length, self.index_n_heads, groups_total)
    modeling = _topk_modeling(self)
    if rows == 0 or modeling is None or not hasattr(modeling, "prepare_compression_groups"):
        reference = _topk_compiled_indexer(self, reference)
        return reference(self, hidden_states, position_embeddings, attention_mask, cache=cache, **kwargs)
    if not torch.compiler.is_compiling():
        QWEN4_QSA_TOPK_STATS["chunked"] += 1
    # Integer indices only: the indexer gets no gradient, so build no autograd graph or saved tensors.
    with torch.no_grad():
        rope = modeling.apply_rotary_pos_emb
        hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
        group_size = self.compress_ratio
        cos, sin = position_embeddings
        qk = self.index_qk_proj(hidden_states)
        q, k = torch.split(
            qk, [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1
        )
        q = self.q_layernorm(q.reshape(*hidden_shape))
        q = rope(q, cos=cos, sin=sin, unsqueeze_dim=2)
        k = k.reshape(*hidden_shape).squeeze(2)
        rope_dim = cos.shape[-1]
        states = torch.cat((k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)
        groups, _tail = modeling.prepare_compression_groups(states, attention_mask, group_size=group_size, tail=None)
        keys, cos_groups, sin_groups = groups.split([self.index_head_dim, rope_dim, rope_dim], dim=-1)
        k = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
        k = rope(k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2).squeeze(2)
        return _qsa_topk_select_rows(
            q, k, attention_mask, self.token_budget, group_size, self.index_head_dim, rows, modeling.select_topk_indices
        )


@torch.compiler.disable
def _qsa_topk_sparse_attend(query, key, value, topk_indices, scaling, backend=None):
    from unsloth_zoo.sparse_attention import sparse_gqa_attn
    QWEN4_QSA_TOPK_STATS["sparse_calls"] = QWEN4_QSA_TOPK_STATS.get("sparse_calls", 0) + 1
    return sparse_gqa_attn(query, key, value, topk_indices, scaling, backend=backend)


def _free_device_bytes(device):
    """Bytes this process can still allocate on `device` (free on the card plus cached blocks, capped by
    torch.cuda.set_per_process_memory_fraction), or None."""
    try:
        free, total = torch.cuda.mem_get_info(device)
        allocated = int(torch.cuda.memory_allocated(device))
        usable = int(free) + int(torch.cuda.memory_reserved(device)) - allocated
    except Exception:
        return None
    try:
        fraction = torch.cuda.get_per_process_memory_fraction(device)
    except Exception:  # torch < 2.6 has no getter
        fraction = 1.0
    if fraction < 1.0:
        usable = min(usable, int(total * fraction) - allocated)
    return max(0, usable)


_QSA_DENSE_DECISIONS = "_unsloth_qsa_dense_exceeds"


def _in_backward():
    task_id = getattr(torch._C, "_current_graph_task_id", None)
    return task_id is not None and task_id() != -1


def _in_strict_recompute():
    """Non-reentrant checkpoint recompute: torch checks its saved tensors against the forward's."""
    try:
        hooks = torch._C._autograd._top_saved_tensors_default_hooks(False)
    except Exception:
        return True
    return hooks is not None and "_recomputation_hook" in getattr(hooks[0], "__qualname__", "")


_STRICT_RECOMPUTE_DETECTED = False


def _detect_strict_recompute():
    """Run at patch time: whether _in_strict_recompute recognises this torch's non-reentrant recompute.
    Never from a forward: its own checkpoint would save into an enclosing checkpoint's hooks. Undetected = always
    replay."""
    global _STRICT_RECOMPUTE_DETECTED
    # torch's own: Unsloth's reentrant shims ignore use_reentrant=False, reading as undetected on later passes.
    from unsloth_zoo.gradient_checkpointing import _torch_checkpoint
    checkpoint = _torch_checkpoint()
    seen = []

    def probe(x):
        if _in_backward():
            seen.append(_in_strict_recompute())
        return (x * 2).sin()

    try:
        if torch._C._autograd._top_saved_tensors_default_hooks(False) is not None:
            return _STRICT_RECOMPUTE_DETECTED
        with torch.inference_mode(False), torch.enable_grad():
            x = torch.ones(1, requires_grad=True, device="cpu")
            checkpoint(probe, x, use_reentrant=False).sum().backward()
        _STRICT_RECOMPUTE_DETECTED = seen == [True]
    except Exception:
        _STRICT_RECOMPUTE_DETECTED = False
    return _STRICT_RECOMPUTE_DETECTED


def _checkpoint_frame_decision(module, device, need):
    """Inside torch's non-reentrant checkpoint: the forward stores its answers on that checkpoint's own frame, in
    call order per module, and the recompute replays them. Layers share one rotary tensor, so an anchor key alone
    lets a later layer's forward overwrite an earlier layer's answer before its backward. None outside one."""
    try:
        from unsloth_zoo.gradient_checkpointing import _torch_checkpoint_frame
        found = _torch_checkpoint_frame()
        if found is None:
            return None
        frame, gid = found
        entries = frame.__dict__.setdefault("_unsloth_qsa_dense", {}).setdefault(id(module), [])
    except Exception:
        return None
    if gid is None:
        free = _free_device_bytes(device)
        exceeds = free is not None and need > free
        entries.append(exceeds)
        return exceeds
    cursor = frame.__dict__.get("_unsloth_qsa_cursor")
    if cursor is None or cursor[0] is not gid:
        cursor = frame._unsloth_qsa_cursor = (gid, {})
    i = cursor[1].get(id(module), 0)
    cursor[1][id(module)] = i + 1
    return entries[i] if i < len(entries) else None


@torch.compiler.disable
def _dense_exceeds_free_bytes(module, device, batch, seq, need, anchor=None):
    """Asks the card in forward. A non-reentrant checkpoint recompute reuses that forward's answer: switching
    dense <-> sparse there saves different tensors and breaks the backward. A reentrant recompute (torch's
    use_reentrant=True, Unsloth's checkpointers) rebuilds the graph, so a dense answer may still fall back to
    sparse. `anchor` (the rotary cos, kept alive by the checkpoint until backward) tells apart same-shape
    forwards awaiting one backward.
    Disabled for Dynamo: traced inside the try block it skips the whole attention frame."""
    replayed = _checkpoint_frame_decision(module, device, need)
    if replayed is not None:
        return replayed
    try:
        decisions = module.__dict__.setdefault(_QSA_DENSE_DECISIONS, {})
    except AttributeError:
        decisions = {}
    key = (str(device), batch, seq, anchor.data_ptr() if isinstance(anchor, torch.Tensor) else None)
    if _in_backward():
        if key in decisions and (decisions[key] or not _STRICT_RECOMPUTE_DETECTED or _in_strict_recompute()):
            return decisions[key]
        free = _free_device_bytes(device)
        return free is not None and need > free
    free = _free_device_bytes(device)
    exceeds = free is not None and need > free
    decisions.pop(key, None)
    while len(decisions) >= 64:
        decisions.pop(next(iter(decisions)))
    decisions[key] = exceeds
    return exceeds


def _dense_scores_exceed_card(hidden_states, batch, heads, seq, module=None, anchor=None):
    """Dense QSA attention without a fused kernel for this head dim (T4 / sm75: SDPA's math path) holds
    [batch, heads, seq, seq] fp32 scores (16 GiB at 16K tokens on Qwen4-35B-A3B). Measured T4 peak, torch 2.14:
    3x the scores (masked scores, _safe_softmax output and mask), 3.5x under grad. True when that cannot fit the
    card: the chunked torch sparse path is then the only one that runs (slower, O(seq * budget) memory)."""
    if not hidden_states.is_cuda:
        return False
    scores = batch * heads * seq * seq * 4
    need = scores * 7 // 2 if torch.is_grad_enabled() else scores * 3
    return _dense_exceeds_free_bytes(module, hidden_states.device, batch, seq, need, anchor)


def _qsa_topk_sparse_ok(module, hidden_states, input_shape, kwargs, position_embeddings=None):
    """"auto" where sparse_gqa_attn has a kernel. Without one: stock dense SDPA (faster than the torch fallback),
    unless its scores cannot fit the card, then "torch"."""
    if (not _qsa_topk_sparse_enabled() or kwargs.get("output_attentions")
            or getattr(module.config, "output_attentions", False)):
        return None
    if getattr(module.config, "_attn_implementation", "sdpa") not in ("sdpa", "eager"):
        return None
    if module.training and module.attention_dropout:
        return None
    from unsloth_zoo.sparse_attention import sparse_gqa_fast_path
    point = hidden_states.new_empty(())
    batch, seq = input_shape
    config = module.config
    query = point.expand(batch, config.num_attention_heads, seq, module.head_dim)
    key = point.expand(batch, config.num_key_value_heads, seq, module.head_dim)
    if sparse_gqa_fast_path(query, key, key):
        return "auto"
    anchor = position_embeddings[0] if isinstance(position_embeddings, (tuple, list)) else None
    if _dense_scores_exceed_card(hidden_states, batch, config.num_attention_heads, seq, module, anchor):
        return "torch"
    return None


# Exact only while each document fits the indexer budget (top-k then keeps every visible group).
QWEN4_QSA_DOC_FLEX_STATS = {"flex": 0, "masks": 0, "over_budget": 0, "fallback": 0}
_DOC_FLEX_BLOCK = 128
_DOC_FLEX_ATTR = "_unsloth_qsa_doc_flex"
_DOC_FLEX_FAILED = {}


def _qsa_doc_flex_mode():
    value = os.environ.get("UNSLOTH_QWEN4_QSA_DOC_FLEX", "1").strip().lower()
    return "0" if value in ("0", "false", "off", "no") else ("force" if value == "force" else "1")


def _qsa_doc_flex_device_ok(query_like, mode):
    if mode == "force":
        return True
    from unsloth_zoo.sparse_attention import _flex_eligible
    key = (query_like.device.type, query_like.device.index, query_like.dtype, query_like.shape[-1])
    return key not in _DOC_FLEX_FAILED and _flex_eligible(query_like)


def _qsa_document_ids(counts, seq, ratio, budget):
    if not isinstance(counts, torch.Tensor) or counts.dim() not in (1, 2) or counts.is_floating_point():
        return None
    counts = torch.atleast_2d(counts)
    if counts.shape[-1] < seq + 1:
        return None
    counts = counts[:, -(seq + 1):].long()
    increments = counts.diff(dim = 1)
    valid = increments > 0
    query_counts = counts[:, 1:].masked_fill(~valid, 0)
    jumps = increments > 1
    sequence_starts = torch.where(jumps, query_counts - 1, 0).cummax(dim = 1)[0]
    visible_groups = query_counts // ratio - sequence_starts // ratio
    unaligned = (sequence_starts % ratio != 0) & valid
    over = (visible_groups.masked_fill(~valid, 0).amax() > budget // ratio) | unaligned.any() | (increments < 0).any()
    if bool(over):
        return None
    documents = jumps.int().cumsum(dim = 1, dtype = torch.int32)
    return torch.where(valid, documents, -1)


def _qsa_document_block_mask(documents):
    from torch.nn.attention.flex_attention import BlockMask
    from unsloth_zoo.sparse_attention import _pack

    block = _DOC_FLEX_BLOCK
    b, s = documents.shape
    n = -(-s // block)
    ids = torch.nn.functional.pad(documents, (0, n * block - s), value = -1)
    tiles = ids.view(b, n, block)
    valid = tiles >= 0
    big = torch.iinfo(torch.int32).max
    low = torch.where(valid, tiles, big).amin(dim = -1)
    high = torch.where(valid, tiles, -1).amax(dim = -1)
    some = valid.any(dim = -1)
    whole = valid.all(dim = -1) & (low == high)
    q_low, q_high, k_low, k_high = low[:, :, None], high[:, :, None], low[:, None, :], high[:, None, :]
    rows = torch.arange(n, device = documents.device)
    lower = rows[None, :, None] >= rows[None, None, :]
    any_visible = lower & some[:, :, None] & some[:, None, :] & (q_low <= k_high) & (k_low <= q_high)
    full = (rows[None, :, None] > rows[None, None, :]) & whole[:, :, None] & whole[:, None, :] & (q_low == k_low)
    partial_count, partial_index = _pack(any_visible & ~full, n)
    full_count, full_index = _pack(full & any_visible, n)

    # Fast mask needs hole-free documents (checked below) and non-decreasing ids (running max = previous document).
    positions = torch.arange(n * block, device = documents.device).expand(b, -1)
    previous = torch.cat([ids.new_full((b, 1), -2), ids.cummax(dim = 1)[0][:, :-1]], dim = 1)
    starts = torch.where((ids != previous) & (ids >= 0), positions, 0).cummax(dim = 1)[0]
    seen = (ids >= 0).int().cumsum(dim = 1)
    before = torch.where(starts > 0, seen.gather(1, (starts - 1).clamp_min(0)), 0)
    if bool(((seen - before == positions - starts + 1) | (ids < 0)).all()):
        starts = torch.where(ids >= 0, starts, positions + 1)

        def mask_mod(b_idx, h_idx, q_idx, kv_idx):
            return (kv_idx >= starts[b_idx, q_idx]) & (q_idx >= kv_idx)
    else:
        def mask_mod(b_idx, h_idx, q_idx, kv_idx):
            doc = ids[b_idx, kv_idx]
            return (ids[b_idx, q_idx] == doc) & (q_idx >= kv_idx) & (doc >= 0)

    return BlockMask.from_kv_blocks(
        partial_count, partial_index, full_count, full_index,
        BLOCK_SIZE = block, mask_mod = mask_mod, seq_lengths = (s, s),
    )


def _mark_block_mask_dynamic(block_mask):
    # Block counts and the mask_mod's per-token tables change with the batch length: unmarked, the compiled flex
    # recompiled again the first time the number of 128-token blocks changed.
    for name in ("kv_num_blocks", "full_kv_num_blocks", "q_num_blocks", "full_q_num_blocks"):
        tensor = getattr(block_mask, name, None)
        if isinstance(tensor, torch.Tensor) and tensor.dim() >= 1:
            torch._dynamo.maybe_mark_dynamic(tensor, tensor.dim() - 1)
    for name in ("kv_indices", "full_kv_indices", "q_indices", "full_q_indices"):
        tensor = getattr(block_mask, name, None)
        if isinstance(tensor, torch.Tensor) and tensor.dim() >= 2:
            torch._dynamo.maybe_mark_dynamic(tensor, tensor.dim() - 2)
            torch._dynamo.maybe_mark_dynamic(tensor, tensor.dim() - 1)
    for cell in getattr(getattr(block_mask, "mask_mod", None), "__closure__", None) or ():
        try:
            tensor = cell.cell_contents
        except ValueError:
            continue
        if isinstance(tensor, torch.Tensor) and tensor.dim() == 2:
            torch._dynamo.maybe_mark_dynamic(tensor, 1)
    return block_mask


def _qsa_doc_flex_entry(counts, seq, ratio, budget):
    key = (seq, ratio, budget, counts.device, None if counts.is_inference() else counts._version)
    cached = getattr(counts, _DOC_FLEX_ATTR, None)
    if cached is not None and key[-1] is not None and cached[0] == key:
        return cached[1]
    documents = _qsa_document_ids(counts, seq, ratio, budget)
    entry = None
    if documents is None:
        QWEN4_QSA_DOC_FLEX_STATS["over_budget"] += 1
    else:
        entry = (documents, _mark_block_mask_dynamic(_qsa_document_block_mask(documents)))
        QWEN4_QSA_DOC_FLEX_STATS["masks"] += 1
    if key[-1] is not None:
        try:
            setattr(counts, _DOC_FLEX_ATTR, (key, entry))
        except Exception:
            pass
    return entry


@torch.compiler.disable
def _qsa_doc_flex_ok(module, hidden_states, attention_mask, kwargs):
    mode = _qsa_doc_flex_mode()
    if mode == "0" or kwargs.get("output_attentions") or getattr(module.config, "output_attentions", False):
        return False
    if kwargs.get("unsloth_qsa_dense_causal") is True:
        return False   # plain causal rows: SDPA's fused is_causal kernels are faster
    if getattr(module.config, "_attn_implementation", "sdpa") not in ("sdpa", "eager"):
        return False
    indexer = getattr(module, "indexer", None)
    if not isinstance(indexer, torch.nn.Module) or (module.training and module.attention_dropout):
        return False
    ratio, budget = getattr(indexer, "compress_ratio", None), getattr(indexer, "token_budget", None)
    if type(ratio) is not int or type(budget) is not int or ratio <= 0 or not isinstance(attention_mask, torch.Tensor):
        return False
    batch, seq = hidden_states.shape[:2]
    if attention_mask.dim() == 2 and attention_mask.shape[0] != batch or attention_mask.dim() == 1 and batch != 1:
        return False
    query_like = hidden_states.new_empty((1, 1, 1, module.head_dim))
    if not _qsa_doc_flex_device_ok(query_like, mode):
        return False
    return _qsa_doc_flex_entry(attention_mask, seq, ratio, budget) is not None


def _doc_flex_function(query, mode):
    if query.device.type == "cpu" and mode == "force":
        from torch.nn.attention.flex_attention import flex_attention
        return flex_attention, None
    from unsloth_zoo.sparse_attention import _compiled_flex, _flex_kernel_options
    return _compiled_flex(), _flex_kernel_options(query)


def _doc_dense_attention(query, key, value, documents, scaling):
    s = query.shape[2]
    positions = torch.arange(s, device = query.device)
    visible = (documents[:, :, None] == documents[:, None, :]) & (documents[:, None, :] >= 0)
    visible = (visible & (positions[:, None] >= positions[None, :]))[:, None]
    groups = query.shape[1] // key.shape[1]
    key, value = key.repeat_interleave(groups, dim = 1), value.repeat_interleave(groups, dim = 1)
    out = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask = visible, scale = scaling)
    return out.masked_fill(~visible.any(dim = -1, keepdim = True), 0)


@torch.compiler.disable
def _qsa_doc_flex_attend(module, query, key, value, attention_mask, scaling, carry = ()):
    # `carry`: the caller's tensors live across this graph break. Its resume restarts from them, and an output of
    # a graph without AOTAutograd's dynamic-dim propagation (older torch) would compile its token length static.
    for tensor in carry:
        torch._dynamo.maybe_mark_dynamic(tensor, 1)
    seq = query.shape[2]
    documents, block_mask = _qsa_doc_flex_entry(
        attention_mask, seq, module.indexer.compress_ratio, module.indexer.token_budget)
    mode = _qsa_doc_flex_mode()
    if query.device.type == "cpu" and torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value)):
        # CPU flex has no backward: CPU training falls back to dense SDPA.
        return _doc_dense_attention(query, key, value, documents, scaling).transpose(1, 2)
    flex, options = _doc_flex_function(query, mode)
    extra = {} if options is None else {"kernel_options": options}
    try:
        out = flex(query, key, value, block_mask = block_mask, scale = float(scaling),
                   enable_gqa = key.shape[1] != query.shape[1], **extra)
        QWEN4_QSA_DOC_FLEX_STATS["flex"] += 1
    except Exception as error:
        if mode == "force" or isinstance(error, torch.OutOfMemoryError) or (
                query.is_cuda and torch.cuda.is_current_stream_capturing()):
            raise
        _DOC_FLEX_FAILED[(query.device.type, query.device.index, query.dtype, query.shape[-1])] = repr(error)[:500]
        QWEN4_QSA_DOC_FLEX_STATS["fallback"] += 1
        logger.warning(f"Unsloth: Qwen4 document flex attention failed, using SDPA: {error}")
        out = _doc_dense_attention(query, key, value, documents, scaling)
    out = out.transpose(1, 2)
    # Eager output: the caller's graph-break resume would otherwise compile its token length static.
    torch._dynamo.maybe_mark_dynamic(out, 1)
    return out


def qwen4_topk_attention_forward(self, hidden_states, position_embeddings, attention_mask=None, cache=None, **kwargs):
    # Compiler copies this source into its cache: use only `torch`, `self`, the arguments, the lazy imports.
    from unsloth_zoo.temporary_patches.qwen4_exp import (
        _topk_reference, _topk_modeling, _qsa_topk_sparse_ok, _qsa_topk_sparse_attend, QWEN4_QSA_TOPK_STATS,
        _qsa_doc_flex_ok, _qsa_doc_flex_attend,
    )
    reference = _topk_reference(self, "attention")
    if cache is None:
        cache = kwargs.pop("past_key_values", None)
    # Dense-causal rows skip this check: calling it graph-breaks once per layer.
    use_doc_flex = (cache is None and kwargs.get("unsloth_qsa_dense_causal") is not True
                    and _qsa_doc_flex_ok(self, hidden_states, attention_mask, kwargs))
    # Read sizes after the break: ints carried into a graph-break resume compile static, so the second
    # batch length recompiled every layer's resume.
    input_shape = hidden_states.shape[:-1]
    if use_doc_flex:
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states, gate = torch.chunk(self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(*input_shape, -1)
        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        rope = _topk_modeling(self).apply_rotary_pos_emb
        query_states, key_states = rope(query_states, key_states, cos, sin)
        if query_states.dtype != value_states.dtype:
            query_states = query_states.to(value_states.dtype)
            key_states = key_states.to(value_states.dtype)
        # Only `self`, `gate` and a dtype cross the attend's graph break (carried tensors get their token dim marked).
        out_dtype = value_states.dtype
        attn_output = _qsa_doc_flex_attend(self, query_states, key_states, value_states, attention_mask, self.scaling,
                                           (gate,))
        attn_output = attn_output.reshape(*gate.shape[:-1], -1).contiguous()
        attn_output = (attn_output * torch.sigmoid(gate)).to(out_dtype)
        return self.o_proj(attn_output), None
    if (
        cache is not None
        or input_shape[-1] <= self.indexer.token_budget + self.indexer.compress_ratio
        or (backend := _qsa_topk_sparse_ok(self, hidden_states, input_shape, kwargs, position_embeddings)) is None
    ):
        if not torch.compiler.is_compiling():
            QWEN4_QSA_TOPK_STATS["reference"] += 1
        return reference(self, hidden_states, position_embeddings, attention_mask=attention_mask, cache=cache, **kwargs)
    hidden_shape = (*input_shape, -1, self.head_dim)
    query_states, gate = torch.chunk(self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
    gate = gate.reshape(*input_shape, -1)
    query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    rope = _topk_modeling(self).apply_rotary_pos_emb
    query_states, key_states = rope(query_states, key_states, cos, sin)
    if query_states.dtype != value_states.dtype:
        query_states = query_states.to(value_states.dtype)
        key_states = key_states.to(value_states.dtype)
    topk_indices = self.indexer(
        hidden_states=hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask,
        cache=None, **kwargs,
    )
    attn_output = _qsa_topk_sparse_attend(
        query_states, key_states, value_states, topk_indices, self.scaling, None if backend == "auto" else backend
    )
    if not torch.compiler.is_compiling():
        QWEN4_QSA_TOPK_STATS["sparse"] += 1
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = (attn_output * torch.sigmoid(gate)).to(value_states.dtype)
    return self.o_proj(attn_output), None


def _topk_forward_matches(function, markers):
    import inspect
    try:
        source = inspect.getsource(inspect.unwrap(function))
    except (OSError, TypeError, ValueError):
        return False
    # A tuple marker matches when any one of its spellings is present.
    return all(any(x in source for x in m) if isinstance(m, tuple) else m in source for m in markers)


_TOPK_INDEXER_MARKERS = (
    # 5.27 appends `, **kwargs` to both calls; the helpers do not read it.
    "prepare_compression_groups(states, attention_mask, group_size=group_size, tail=tail",
    # transformers after 5.27.1 writes the same product as an einsum.
    (
        "scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1))",
        'scores = torch.einsum("bqhd,bkd->bqhk", q.float(), k.float())',
    ),
    "scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)",
    "return select_compression_indices(scores, attention_mask, self.token_budget, group_size=group_size",
)
_TOPK_ATTENTION_MARKERS = (
    "self.indexer(", "torch.chunk(", "self.head_dim * 2", "self.q_norm(", "self.k_norm(",
    "apply_rotary_pos_emb(query_states, key_states, cos, sin)", "build_attention_mask_from_topk(",
    "torch.sigmoid(gate)", "self.o_proj(",
)


def _patch_qwen4_topk_qsa(modeling, prefix):
    select = getattr(modeling, "select_compression_indices", None)
    if select is None or not hasattr(modeling, "select_topk_indices"):
        return
    if not _topk_forward_matches(select, ("counts.diff(dim=1)", "cummax(dim=1)", "select_topk_indices(scores, group_budget)",
                                          "torch.searchsorted(attention_mask, indices.flatten(1), right=True, out_int32=True)")):
        return
    _detect_strict_recompute()
    for suffix, name, wanted, markers in (
        ("indexer", f"{prefix}TextQSAIndexer", qwen4_topk_indexer_forward, _TOPK_INDEXER_MARKERS),
        ("attention", f"{prefix}TextAttention", qwen4_topk_attention_forward, _TOPK_ATTENTION_MARKERS),
    ):
        cls = getattr(modeling, name, None)
        if cls is None or cls.forward is wanted:
            continue
        if not _is_transformers_indexer_forward(cls.forward) or not _topk_forward_matches(cls.forward, markers):
            continue
        try:
            _TOPK_REFERENCE[(name, suffix)] = cls.forward
            _TOPK_MODELING[name] = modeling
            cls.forward = wanted
        except Exception as e:
            if UNSLOTH_ENABLE_LOGGING:
                logger.warning(f"Unsloth: Could not patch {name}.forward for chunked QSA: {e}")


def _patch_qwen4_exp_rest(modeling, prefix="Qwen4Exp"):
    global _reference_attention_forward, _reference_ple_forward, _reference_qwen4_moe_ple_forward
    moe = prefix == "Qwen4Moe"
    indexer_cls = getattr(modeling, f"{prefix}TextQSAIndexer", None)
    # qwen4_moe ships (5.26) with the top-k indexer only.
    topk_indexer = moe or _indexer_selects_topk(modeling)
    if topk_indexer:
        _patch_qwen4_topk_qsa(modeling, prefix)
        try:
            patch_qwen4_qsa_dense_causal(modeling, prefix)
        except Exception as e:
            if UNSLOTH_ENABLE_LOGGING:
                logger.warning(f"Unsloth: Could not patch {prefix} dense-causal QSA: {e}")
    if indexer_cls is not None and not topk_indexer:
        # The kill switch drops the fast within-budget path but keeps the filled-slot guard.
        wanted = qwen4_exp_qsa_indexer_forward if _fast_qsa_enabled() else qwen4_exp_qsa_indexer_forward_guarded
        current = indexer_cls.forward
        try:
            if current in (qwen4_exp_qsa_indexer_forward, qwen4_exp_qsa_indexer_forward_guarded):
                if _reference_qsa_forward is not None:
                    indexer_cls.forward = wanted
            # Never take the compiler's copy (which calls us) as the reference.
            elif _is_transformers_indexer_forward(current):
                _make_fast_indexer_forward(current)
                indexer_cls.forward = wanted
        except Exception as e:
            if UNSLOTH_ENABLE_LOGGING:
                logger.warning(f"Unsloth: Could not patch {prefix}TextQSAIndexer.forward: {e}")

    attention_cls = getattr(modeling, f"{prefix}TextAttention", None)
    if (
        attention_cls is not None
        and not topk_indexer
        and _sparse_attn_enabled()
        and attention_cls.forward is not qwen4_exp_attention_forward
        and _is_transformers_indexer_forward(attention_cls.forward)
        and _attention_forward_mirrored(attention_cls.forward)
    ):
        try:
            _reference_attention_forward = attention_cls.forward
            attention_cls.forward = qwen4_exp_attention_forward
        except Exception as e:
            if UNSLOTH_ENABLE_LOGGING:
                logger.warning(f"Unsloth: Could not patch {prefix}TextAttention.forward: {e}")

    ple_cls = getattr(modeling, f"{prefix}TextPLELayer", None)
    if (
        ple_cls is not None
        and ple_cls.forward is not qwen4_exp_ple_layer_forward
        and _is_transformers_indexer_forward(ple_cls.forward)
    ):
        try:
            if moe:
                _reference_qwen4_moe_ple_forward = _without_unset_kernel_funcs(ple_cls.forward)
            else:
                _reference_ple_forward = _without_unset_kernel_funcs(ple_cls.forward)
            ple_cls.forward = qwen4_exp_ple_layer_forward
        except Exception as e:
            if UNSLOTH_ENABLE_LOGGING:
                logger.warning(f"Unsloth: Could not patch {prefix}TextPLELayer.forward: {e}")
    try:
        patch_qwen4_exp_ple_dynamic_conv(modeling, prefix)
    except Exception as e:
        if UNSLOTH_ENABLE_LOGGING:
            logger.warning(f"Unsloth: Could not patch {prefix}TextPLELayer's short conv: {e}")

    experts_cls = getattr(modeling, f"{prefix}TextExperts", None)
    block_cls = getattr(modeling, f"{prefix}TextSparseMoeBlock", None)
    if experts_cls is None or block_cls is None:
        return
    try:
        from .moe_utils import patch_param_wrapper_for_moe
        from .qwen3_moe import (
            _make_qwen_moe_lora_extractor,
            _make_qwen_moe_experts_forward,
            _make_qwen_moe_sparse_moe_block_forward,
        )
        patch_param_wrapper_for_moe()
        experts_cls._unsloth_lora_extractor_fn = staticmethod(_make_qwen_moe_lora_extractor())
        patch_function(
            experts_cls, "forward",
            _make_qwen_moe_experts_forward(module_name="unsloth_zoo.temporary_patches.qwen4_exp"),
        )
        patch_function(
            block_cls, "forward",
            _make_qwen_moe_sparse_moe_block_forward(
                use_shared_expert=True, module_name="unsloth_zoo.temporary_patches.qwen4_exp",
            ),
        )
    except Exception as e:
        if UNSLOTH_ENABLE_LOGGING:
            logger.warning(f"Unsloth: Could not patch {prefix} MoE: {e}")


TEMPORARY_PATCHES.append(patch_qwen4_exp)
