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

"""Flex sparse attention above the indexer budget; needs CUDA sm80+/ROCm with Triton, bf16/fp16, q_len >= 16, no dropout
or output_attentions, outside torch.compile; failures latch to dense; UNSLOTH_SPARSE_ATTN_FLEX=0 and
UNSLOTH_SPARSE_INDEXER_CHUNKED=0 disable; transformers >= 5.17."""

__all__ = [
    "patch_minimax_m3_sparse_flex",
    "patch_dsa_sparse_flex",
]

import gc
import inspect
import os
import traceback

import torch

from .common import TEMPORARY_PATCHES, UNSLOTH_ENABLE_LOGGING, publish_to_modeling_module
from .utils import logger
from . import sparse_attention as _skip
from .sparse_attention import _transformers_tested
from unsloth_zoo.flex_attention import sparse_blocks as _sb
from unsloth_zoo.flex_attention.sparse import probe_flex_backward, sparse_indexer_chunked_enabled

# family -> modeling module, bound at patch time
_MODELING = {}
# Module level since the compiler rebuilds classes; within budget: exact skip, else upstream.
_INNER_INDEXER = {}
_DSA_FAMILY = {"DeepseekV32Indexer": "deepseek_v32", "GlmMoeDsaIndexer": "glm_moe_dsa"}


def _modeling(name):
    return _skip._modeling_module(name)


def _indexer_base(cls, model_type, skip_forward, skip_installer):
    """Returns (upstream forward, forward to delegate within-budget calls to), or None; the exact skip installs first so
    its bitwise-identical path runs whichever patch loads first, and above the budget this module takes over.
    `skip_forward` may be a tuple (DSA: the pre-5.26 and the 5.26+ compressed skip forwards)."""
    skip_installer()
    current = cls.forward
    if current in (skip_forward if isinstance(skip_forward, tuple) else (skip_forward,)):
        upstream = _skip._REFERENCE.get(f"{model_type}.indexer")
        return (upstream, current) if upstream is not None else None
    if _skip._is_transformers_function(current, model_type):
        return current, current
    return None


def _source_has(function, needles):
    source = _skip._source(function)
    return bool(source) and all(n in source for n in needles)


def _dsa_min_keys():
    """UNSLOTH_SPARSE_ATTN_DSA_MIN_KEYS override, else None (flex from the budget)."""
    env = os.environ.get("UNSLOTH_SPARSE_ATTN_DSA_MIN_KEYS")
    if env:
        try:
            return int(env)
        except ValueError:
            pass
    return None


# --------------------------------------------------------------------------------------
# MiniMax M3
# --------------------------------------------------------------------------------------
_MINIMAX_ATTN_NEEDLES = (
    "block_indices = self.indexer(hidden_states, position_embeddings, past_key_values, position_ids)",
    "attention_mask = self.indexer.build_block_mask(",
    "past_key_values.update(key_states, value_states, self.layer_idx)",
)
_MINIMAX_INDEXER_NEEDLES = (
    "idx_k = past_key_values.layers[self.layer_idx].update_index(idx_k)",
    "block_scores = scores.amax(dim=-1)",
    "return topk_indices.masked_fill(topk_scores == float(\"-inf\"), -1)",
)


def _flex_or_none(kind, label, fn, query, key, value, *args):
    """The flex attention call (backward probed once per shape), or None after a latched failure."""
    try:
        probe_flex_backward(_sb._failure_key(kind, query, key, value), fn, args)
        return fn(*args)
    except Exception as error:
        # Under CUDA graph capture the graph is invalid; re-raise, shape class is not at fault.
        if query.is_cuda and torch.cuda.is_current_stream_capturing():
            raise
        _sb.record_failure(kind, query, key, value, error)
        logger.warning(f"Unsloth: {label} sparse flex attention failed, using the dense path: {error}")
        _release_failure(error)
        return None


def _release_failure(error):
    """Failed flex traceback frames hold CUDA tensors in cycles only a full gc frees (+25% later peak)."""
    seen, stack = set(), [error]
    while stack:
        e = stack.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        traceback.clear_frames(e.__traceback__)  # skips frames still executing (this caller's)
        stack += [e.__cause__, e.__context__]
    del error, e, stack
    gc.collect()


# Inside Unsloth's decoder-layer compile, the mask build and flex call run outside the graph (one break per layer, like
# its flex split mode), since inside a larger graph they miscompiled; within the budget nothing leaves.
_flex_or_none_outside = torch.compiler.disable(_flex_or_none)
_minimax_select_outside = torch.compiler.disable(_sb.minimax_m3_select_blocks)
_minimax_select_compressed_outside = torch.compiler.disable(_sb.minimax_m3_select_blocks_compressed)
_dsa_select_outside = torch.compiler.disable(_sb.dsa_select_topk)
_dsa_select_compressed_outside = torch.compiler.disable(_sb.dsa_select_topk_compressed)


def _run_flex(*args):
    return (_flex_or_none_outside if torch.compiler.is_compiling() else _flex_or_none)(*args)


def _chunked(eager, outside):
    # Inside a block the chunked indexer runs eagerly; compiled, it would score in one chunk (full memory).
    return outside if torch.compiler.is_compiling() and _sb.in_unsloth_block() else eager


def unsloth_minimax_m3_indexer_forward(self, hidden_states, position_embeddings, past_key_values, position_ids):
    if sparse_indexer_chunked_enabled():
        k_len = _skip._minimax_index_key_len(self, hidden_states.shape[1], past_key_values)
        if k_len is not None and -(-k_len // self.block_size) > self.topk_blocks:
            m = _MODELING["minimax_m3_vl"]
            return _chunked(_sb.minimax_m3_select_blocks, _minimax_select_outside)(
                self, hidden_states, position_embeddings, past_key_values, position_ids, m.apply_rotary_pos_emb,
            )
    # Within the budget: the exact skip (or upstream when the skip is off / not installed).
    return _INNER_INDEXER["minimax_m3_vl"](self, hidden_states, position_embeddings, past_key_values, position_ids)


def unsloth_minimax_m3_compressed_indexer_forward(self, hidden_states, position_embeddings, attention_mask, cache = None, **kwargs):
    """transformers 5.26+ indexer (count mask, keys through update_compressed_states): query-chunked scoring when the
    keys span more blocks than index_topk_blocks; otherwise the exact skip (or upstream when the skip is off)."""
    if sparse_indexer_chunked_enabled() and attention_mask is not None and attention_mask.ndim == 2:
        # The count mask has one entry per key slot plus one; without a cache the keys are this call's tokens.
        k_len = hidden_states.shape[1] if cache is None else attention_mask.shape[-1] - 1
        if -(-k_len // self.block_size) > self.topk_blocks:
            m = _MODELING["minimax_m3_vl"]
            return _chunked(_sb.minimax_m3_select_blocks_compressed, _minimax_select_compressed_outside)(
                self, hidden_states, position_embeddings, attention_mask, cache, m.apply_rotary_pos_emb,
                m.select_topk_indices,
            )
    return _INNER_INDEXER["minimax_m3_vl"](self, hidden_states, position_embeddings, attention_mask, cache = cache, **kwargs)


def unsloth_minimax_m3_sparse_attention_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values = None, **kwargs):
    m = _MODELING["minimax_m3_vl"]
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = m.apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

    attention_interface = m.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, m.eager_attention_forward
    )
    block_indices = None
    if self.indexer is not None:
        position_ids = kwargs.get("position_ids")
        if position_ids is None:
            position_ids = torch.arange(
                key_states.shape[2] - query_states.shape[2], key_states.shape[2], device = query_states.device
            )
        position_ids = (position_ids if position_ids.ndim > 1 else position_ids.unsqueeze(0)).expand(
            query_states.shape[0], -1
        )
        block_indices = self.indexer(hidden_states, position_embeddings, past_key_values, position_ids)
        if _sb.minimax_m3_flex_eligible(self, query_states, key_states, attention_mask, kwargs):
            attn_output = _run_flex(
                "minimax_m3", "MiniMax M3", _sb.minimax_m3_flex_attention, query_states, key_states, key_states,
                query_states, key_states, value_states, block_indices, attention_mask,
                position_ids, self.scaling, self.indexer.block_size,
            )
            if attn_output is not None:
                return self.o_proj(attn_output.reshape(*input_shape, -1).contiguous()), None
        if self.config._attn_implementation in ("eager", "sdpa"):
            attention_mask = self.indexer.build_block_mask(
                block_indices,
                attention_mask,
                key_states.shape[2],
                query_states.dtype,
                query_states.device,
                position_ids,
            )

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout = 0.0 if not self.training else self.attention_dropout,
        scaling = self.scaling,
        block_indices = block_indices,
        **kwargs,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    return self.o_proj(attn_output), attn_weights


def patch_minimax_m3_sparse_flex():
    if not _transformers_tested():
        return
    m = _modeling("minimax_m3_vl")
    if m is None:
        return
    attn = getattr(m, "MiniMaxM3VLAttention", None)
    indexer = getattr(m, "MiniMaxM3VLIndexer", None)
    if attn is None or indexer is None or any(
        getattr(f, "_unsloth_sparse_flex", False) for f in (attn.forward, indexer.forward)
    ):
        return
    base = _indexer_base(
        indexer, "minimax_m3_vl",
        (_skip.minimax_m3_indexer_forward, _skip.minimax_m3_compressed_indexer_forward),
        _skip.patch_minimax_m3_sparse_skip,
    )
    if base is not None and _minimax_compressed_layout(m, indexer, base[0]):
        _install_minimax_compressed_indexer(m, indexer, base)
        return
    if base is None or not _source_has(attn.forward, _MINIMAX_ATTN_NEEDLES) or not _source_has(base[0], _MINIMAX_INDEXER_NEEDLES):
        if UNSLOTH_ENABLE_LOGGING:
            logger.info("Unsloth: MiniMax M3 attention source differs from the supported layout; sparse flex not installed.")
        return
    _MODELING["minimax_m3_vl"] = m
    publish_to_modeling_module(
        m,
        unsloth_minimax_m3_sparse_attention_forward = unsloth_minimax_m3_sparse_attention_forward,
        unsloth_minimax_m3_indexer_forward = unsloth_minimax_m3_indexer_forward,
    )

    def forward(self, hidden_states, position_embeddings, attention_mask, past_key_values = None, cache = None, **kwargs):
        return unsloth_minimax_m3_sparse_attention_forward(
            self, hidden_states, position_embeddings, attention_mask,
            past_key_values if cache is None else cache, **kwargs
        )

    def indexer_forward(self, hidden_states, position_embeddings, past_key_values, position_ids):
        return unsloth_minimax_m3_indexer_forward(self, hidden_states, position_embeddings, past_key_values, position_ids)

    indexer._unsloth_original_forward, indexer._unsloth_inner_forward = base
    _INNER_INDEXER["minimax_m3_vl"] = base[1]
    forward._unsloth_sparse_flex = True
    indexer_forward._unsloth_sparse_flex = True
    attn.forward = forward
    indexer.forward = indexer_forward
    if UNSLOTH_ENABLE_LOGGING:
        logger.info("Unsloth: MiniMax M3 sparse attention runs on flex attention above the selection budget.")


# transformers 5.26+: the indexer takes the cumulative-count mask, stores its keys through update_compressed_states and
# returns (block ids, token ids); the attention builds its mask from the token ids (build_attention_mask_from_topk), so
# only the indexer is patched there (query-chunked scoring above the budget) and the attention stays upstream (no flex).
_MINIMAX_COMPRESSED_NEEDLES = (
    "idx_q = self.q_norm(self.q_proj(hidden_states).view(batch, q_len, -1, self.head_dim)).transpose(1, 2)",
    "scores = torch.matmul(idx_q.float(), idx_k.float().transpose(-1, -2))",
    "scores = F.pad(scores, (0, pad), value=float(\"-inf\"))",
    "block_scores = scores.unflatten(-1, (num_blocks, self.block_size)).amax(dim=-1)",
    "if self.local_blocks > 0:",
    "block_positions = torch.arange(block_scores.shape[-1], device=idx_k.device)",
    "distance = query_positions[..., None] // self.block_size - block_positions",
    "local = (distance >= 0) & (distance < self.local_blocks)",
    "block_scores = block_scores.masked_fill(local[:, None] & (block_scores != float(\"-inf\")), float(\"inf\"))",
)


def _minimax_compressed_layout(m, indexer, upstream):
    """The 5.26+ indexer layout that minimax_m3_select_blocks_compressed mirrors line by line."""
    return (
        getattr(indexer, "build_block_mask", None) is None
        and callable(getattr(m, "select_topk_indices", None))
        and callable(getattr(m, "apply_rotary_pos_emb", None))
        and _skip._is_transformers_function(upstream, "minimax_m3_vl")
        and _skip._has_lines(upstream, _skip._MINIMAX_COMPRESSED_SOURCE + _MINIMAX_COMPRESSED_NEEDLES)
    )


def _install_minimax_compressed_indexer(m, indexer, base):
    _MODELING["minimax_m3_vl"] = m
    publish_to_modeling_module(
        m, unsloth_minimax_m3_compressed_indexer_forward = unsloth_minimax_m3_compressed_indexer_forward,
    )

    def indexer_forward(self, hidden_states, position_embeddings, attention_mask, cache = None, past_key_values = None, **kwargs):
        return unsloth_minimax_m3_compressed_indexer_forward(
            self, hidden_states, position_embeddings, attention_mask,
            past_key_values if cache is None else cache, **kwargs,
        )

    indexer._unsloth_original_forward, indexer._unsloth_inner_forward = base
    _INNER_INDEXER["minimax_m3_vl"] = base[1]
    indexer_forward._unsloth_sparse_flex = True
    indexer.forward = indexer_forward
    if UNSLOTH_ENABLE_LOGGING:
        logger.info("Unsloth: MiniMax M3 indexer scores in query chunks above the selection budget (no flex on 5.26+).")


TEMPORARY_PATCHES.append(patch_minimax_m3_sparse_flex)


# --------------------------------------------------------------------------------------
# DSA: DeepSeek V3.2 and GLM-MoE-DSA
# --------------------------------------------------------------------------------------
_DSA_ATTN_NEEDLES = (
    "key_states, value_states = self.expand_kv(k_pass, k_rot)",
    "attention_mask[:, 0, :, :],",
    ".scatter(-1, topk_indices.long(), False)",
)
# Where the KV cache is written: expanded K / V (5.17) or the latent before expand_kv (5.18+).
_DSA_CACHE_EXPANDED = "key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)"
_DSA_CACHE_LATENT = "k_pass, k_rot = past_key_values.update(k_pass, k_rot, self.layer_idx)"
_DSA_LATENT_CACHE = {}
_DSA_INDEXER_NEEDLES = (
    "k = past_key_values.update_indexer(k, self.layer_idx)",
    "index_scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)",
    "return index_scores.topk(topk, dim=-1).indices.to(torch.int32)",
)
# Indexer RoPE: DeepSeek V3.2 half-split, GLM-MoE-DSA interleaved.
_DSA_INDEXER_ROPE = {"deepseek_v32": "apply_rotary_pos_emb", "glm_moe_dsa": "apply_rotary_pos_emb_interleave"}


def unsloth_dsa_indexer_forward(self, hidden_states, q_resid, position_embeddings, attention_mask, position_ids = None, past_key_values = None):
    family = _DSA_FAMILY[type(self).__name__]
    if sparse_indexer_chunked_enabled() and attention_mask.shape[-1] > self.index_topk:
        rope = getattr(_MODELING[family], _DSA_INDEXER_ROPE[family])
        return _chunked(_sb.dsa_select_topk, _dsa_select_outside)(
            self, hidden_states, q_resid, position_embeddings, attention_mask, past_key_values, rope, family,
        )
    # Within the budget: the exact skip (or upstream when the skip is off / not installed).
    return _INNER_INDEXER[family](
        self, hidden_states, q_resid, position_embeddings, attention_mask, position_ids, past_key_values,
    )


@torch.no_grad()
def unsloth_dsa_compressed_indexer_forward(self, hidden_states, q_resid, position_embeddings, attention_mask, cache = None, **kwargs):
    """transformers 5.26+ indexer (counts mask, compacted keys): query-chunked scoring when the mask spans more keys
    than index_topk; otherwise the exact skip (or upstream when the skip is off)."""
    family = _DSA_FAMILY[type(self).__name__]
    if sparse_indexer_chunked_enabled() and attention_mask.shape[-1] - 1 > self.index_topk:
        m = _MODELING[family]
        rope = getattr(m, _DSA_INDEXER_ROPE[family])
        return _chunked(_sb.dsa_select_topk_compressed, _dsa_select_compressed_outside)(
            self, hidden_states, q_resid, position_embeddings, attention_mask, cache, rope, m, family,
        )
    # Counts never exceed the mask's key span, so within it top-k keeps every visible key.
    return _INNER_INDEXER[family](
        self, hidden_states, q_resid, position_embeddings, attention_mask, cache = cache, **kwargs,
    )


def _dsa_attention(self, family, hidden_states, position_embeddings, attention_mask, past_key_values, position_ids, prev_topk_indices, kwargs):
    m = _MODELING[family]
    batch_size, seq_length = hidden_states.shape[:-1]
    query_shape = (batch_size, seq_length, -1, self.qk_head_dim)

    q_resid = self.q_a_layernorm(self.q_a_proj(hidden_states))
    q_states = self.q_b_proj(q_resid).view(query_shape).transpose(1, 2)
    q_pass, q_rot = torch.split(q_states, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim = -1)

    compressed_kv = self.kv_a_proj_with_mqa(hidden_states)
    kv_pass, k_rot = torch.split(compressed_kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim = -1)
    k_pass = self.kv_a_layernorm(kv_pass).view(batch_size, 1, seq_length, self.kv_lora_rank)
    k_rot = k_rot.view(batch_size, 1, seq_length, self.qk_rope_head_dim)
    cos, sin = position_embeddings
    q_rot, k_rot = m.apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)

    latent_cache = _DSA_LATENT_CACHE[family]
    if past_key_values is not None and latent_cache:
        k_pass, k_rot = past_key_values.update(k_pass, k_rot, self.layer_idx)

    query_states = torch.cat((q_pass, q_rot), dim = -1)
    key_states, value_states = self.expand_kv(k_pass, k_rot)

    if past_key_values is not None and not latent_cache:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

    if getattr(self, "indexer", None) is not None:
        topk_indices = self.indexer(
            hidden_states,
            q_resid,
            position_embeddings,
            attention_mask[:, 0, :, :],
            position_ids,
            past_key_values = past_key_values,
        )
    else:
        if prev_topk_indices is None:
            raise ValueError("Shared DSA layers require top-k indices from a previous full indexer layer.")
        topk_indices = prev_topk_indices

    if _sb.dsa_flex_eligible(self, query_states, key_states, value_states, attention_mask, kwargs, _dsa_min_keys()):
        attn_output = _run_flex(
            "dsa", family, _sb.dsa_flex_attention, query_states, key_states, value_states,
            query_states, key_states, value_states, topk_indices, attention_mask, self.scaling, family,
        )
        if attn_output is not None:
            return self.o_proj(attn_output.reshape(batch_size, seq_length, -1).contiguous()), None, topk_indices

    sparse_indices = None
    if self.config._attn_implementation in ("eager", "sdpa"):
        index_mask = (
            topk_indices.new_ones((batch_size, seq_length, key_states.shape[2]), dtype = torch.bool)
            .scatter(-1, topk_indices.long(), False)
            .unsqueeze(1)
        )
        if attention_mask.dtype == torch.bool:
            attention_mask = attention_mask & ~index_mask
        else:
            attention_mask = attention_mask.masked_fill(index_mask, torch.finfo(hidden_states.dtype).min)
    else:
        sparse_indices = topk_indices

    attention_interface = m.ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, m.eager_attention_forward
    )
    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout = 0.0 if not self.training else self.attention_dropout,
        scaling = self.scaling,
        indices = sparse_indices,
        **kwargs,
    )
    attn_output = attn_output.reshape(batch_size, seq_length, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights, topk_indices


def unsloth_deepseek_v32_sparse_attention_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values = None, position_ids = None, **kwargs):
    out, weights, _ = _dsa_attention(
        self, "deepseek_v32", hidden_states, position_embeddings, attention_mask, past_key_values, position_ids, None, kwargs,
    )
    return out, weights


def unsloth_glm_moe_dsa_sparse_attention_forward(self, hidden_states, position_embeddings, attention_mask, past_key_values = None, position_ids = None, prev_topk_indices = None, **kwargs):
    return _dsa_attention(
        self, "glm_moe_dsa", hidden_states, position_embeddings, attention_mask, past_key_values, position_ids, prev_topk_indices, kwargs,
    )


def _patch_dsa_family(family, attn_name, indexer_name, attention_forward):
    if not _transformers_tested():
        return False
    m = _modeling(family)
    if m is None:
        return False
    attn = getattr(m, attn_name, None)
    indexer = getattr(m, indexer_name, None)
    if attn is None or indexer is None or any(
        getattr(f, "_unsloth_sparse_flex", False) for f in (attn.forward, indexer.forward)
    ):
        return False
    skip_forward, skip_installer = {
        "deepseek_v32": (
            (_skip.deepseek_v32_indexer_forward, _skip.deepseek_v32_compressed_indexer_forward),
            _skip.patch_deepseek_v32_sparse_skip,
        ),
        "glm_moe_dsa": (
            (_skip.glm_moe_dsa_indexer_forward, _skip.glm_moe_dsa_compressed_indexer_forward),
            _skip.patch_glm_moe_dsa_sparse_skip,
        ),
    }[family]
    base = _indexer_base(indexer, family, skip_forward, skip_installer)
    rope = getattr(m, _DSA_INDEXER_ROPE[family], None)
    if base is not None and rope is not None and _dsa_compressed_layout(m, base[0], family):
        return _install_dsa_compressed_indexer(family, m, indexer, base)
    if (
        base is None
        or rope is None
        or not hasattr(m, "apply_rotary_pos_emb_interleave")
        or not _source_has(attn.forward, _DSA_ATTN_NEEDLES)
        or not _source_has(base[0], _DSA_INDEXER_NEEDLES)
        or _DSA_INDEXER_ROPE[family] + "(q_rot, k_rot, cos, sin, unsqueeze_dim=2)" not in _skip._source(base[0])
    ):
        if UNSLOTH_ENABLE_LOGGING:
            logger.info(f"Unsloth: {family} attention source differs from the supported layout; sparse flex not installed.")
        return False
    source = _skip._source(attn.forward)
    expanded, latent = _DSA_CACHE_EXPANDED in source, _DSA_CACHE_LATENT in source
    if expanded == latent:
        return False
    _DSA_LATENT_CACHE[family] = latent
    _MODELING[family] = m
    publish_to_modeling_module(
        m,
        **{f"unsloth_{family}_sparse_attention_forward": attention_forward},
        unsloth_dsa_indexer_forward = unsloth_dsa_indexer_forward,
    )
    if family == "deepseek_v32":
        def forward(self, hidden_states, position_embeddings, attention_mask, past_key_values = None, position_ids = None, cache = None, **kwargs):
            return unsloth_deepseek_v32_sparse_attention_forward(
                self, hidden_states, position_embeddings, attention_mask,
                past_key_values if cache is None else cache, position_ids, **kwargs
            )
    else:
        def forward(self, hidden_states, position_embeddings, attention_mask, past_key_values = None, position_ids = None, prev_topk_indices = None, cache = None, **kwargs):
            return unsloth_glm_moe_dsa_sparse_attention_forward(
                self, hidden_states, position_embeddings, attention_mask,
                past_key_values if cache is None else cache, position_ids, prev_topk_indices, **kwargs
            )

    def indexer_forward(self, hidden_states, q_resid, position_embeddings, attention_mask, position_ids = None, past_key_values = None, cache = None):
        return unsloth_dsa_indexer_forward(
            self, hidden_states, q_resid, position_embeddings, attention_mask, position_ids,
            past_key_values if cache is None else cache,
        )

    indexer._unsloth_original_forward, indexer._unsloth_inner_forward = base
    _INNER_INDEXER[family] = base[1]
    attn._unsloth_upstream_forward = attn.forward
    forward._unsloth_sparse_flex = True
    indexer_forward._unsloth_sparse_flex = True
    attn.forward = forward
    indexer.forward = indexer_forward
    return True


# transformers 5.26+: the indexer compacts keys to valid-token ranks (prepare_indexer_keys), stores them through
# update_compressed_states, gets right-aligned cumulative valid-token counts as its mask and maps ranks back to physical
# KV indices (select_indexer_tokens). The attention builds its mask from those indices (build_attention_mask_from_topk)
# and gets no dense causal mask, so only the indexer is patched there; flex stays on the pre-5.26 layout.
_DSA_COMPRESSED_KEY_NEEDLES = (
    "q = self.wq_b(q_resid).view(batch_size, seq_len, self.n_heads, self.head_dim)",
    "q_rot, q_pass = torch.split(q, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)",
    "k = self.k_norm(self.wk(hidden_states)).unsqueeze(2)",
    "k_rot, k_pass = torch.split(k, [self.qk_rope_head_dim, self.head_dim - self.qk_rope_head_dim], dim=-1)",
    "q = torch.cat([q_rot, q_pass], dim=-1)",
    "k = torch.cat([k_rot, k_pass], dim=-1).squeeze(2)",
    "scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1))",
    "scores = F.relu(scores * self.softmax_scale)",
    "weights = self.weights_proj(hidden_states.to(self.weights_proj.weight.dtype)).float()",
    "weights = weights * self.n_heads**-0.5",
    "scores = torch.matmul(weights.unsqueeze(-2), scores).squeeze(-2)",
)


def _dsa_compressed_layout(m, upstream, family):
    """The 5.26+ indexer layout that dsa_select_topk_compressed mirrors (helpers checked by the skip's layout check)."""
    rope_line = f"q_rot, k_rot = {_DSA_INDEXER_ROPE[family]}(q_rot, k_rot, cos, sin, unsqueeze_dim=2)"
    return _skip._dsa_compressed_layout_ok(m, upstream) and _skip._has_lines(
        upstream, _DSA_COMPRESSED_KEY_NEEDLES + (rope_line,)
    )


def _install_dsa_compressed_indexer(family, m, indexer, base):
    _MODELING[family] = m
    publish_to_modeling_module(m, unsloth_dsa_compressed_indexer_forward = unsloth_dsa_compressed_indexer_forward)

    def indexer_forward(self, hidden_states, q_resid, position_embeddings, attention_mask, cache = None, past_key_values = None, **kwargs):
        return unsloth_dsa_compressed_indexer_forward(
            self, hidden_states, q_resid, position_embeddings, attention_mask,
            past_key_values if cache is None else cache, **kwargs,
        )

    indexer._unsloth_original_forward, indexer._unsloth_inner_forward = base
    _INNER_INDEXER[family] = base[1]
    indexer_forward._unsloth_sparse_flex = True
    indexer.forward = indexer_forward
    if UNSLOTH_ENABLE_LOGGING:
        logger.info(f"Unsloth: {family} DSA indexer scores in query chunks above the selection budget (no flex on 5.26+).")
    return "indexer"


def patch_dsa_sparse_flex():
    for family, attn_name, indexer_name, fn in (
        ("deepseek_v32", "DeepseekV32Attention", "DeepseekV32Indexer", unsloth_deepseek_v32_sparse_attention_forward),
        ("glm_moe_dsa", "GlmMoeDsaAttention", "GlmMoeDsaIndexer", unsloth_glm_moe_dsa_sparse_attention_forward),
    ):
        try:
            if _patch_dsa_family(family, attn_name, indexer_name, fn) is True and UNSLOTH_ENABLE_LOGGING:
                logger.info(f"Unsloth: {family} sparse attention runs on flex attention above the selection budget.")
        except Exception as error:
            logger.warning(f"Unsloth: could not install {family} sparse flex attention: {error}")


TEMPORARY_PATCHES.append(patch_dsa_sparse_flex)
