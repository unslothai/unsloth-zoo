"""Backward kernels and launcher for Triton gather attention."""


# Modified by Unsloth: postponed annotations so the PEP 604 unions import on Python 3.9.
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

# Modified by Unsloth: package-absolute import of the vendored attn_gym.
from unsloth_zoo._vendored.attn_gym._backends.triton.tune import TritonTuner
from unsloth_zoo._vendored.attn_gym._backends.triton.utils import (
    can_use_tma,
    ptr_offset,
    query_map_offset_dtype,
    requires_int64_offsets,
)

from .forward import ROPE_REQUIREMENTS
from .primitives import (
    cat_rows,
    cat_vectors,
    TileConfig,
    can_use_shared_kv_schedule,
    causal_window_mask,
    load_bhsd,
    load_document_bounds,
    offset_strides,
    optional_strides,
    prune_wide_backward_configs,
    select_tiles,
    store_bhsd,
    tuning_key,
)
from .shared_backward import (
    BWD_DQ_SHARED,
    BWD_DSPARSE_KV_SHARED,
    BWD_DSPARSE_KV_SHARED_ATOMIC,
)


# Counts drop only the multiple-of-16 hint; == 1 folds the single-document search.
@triton.jit(do_not_specialize_on_alignment=["num_documents", "SPARSE_SEQ_LEN"])
def _gather_attn_bwd_dq(
    query_ptr,
    sparse_kv_ptr,
    local_kv_ptr,
    kv_indices_ptr,
    cu_seqlens_ptr,
    cu_seqlens_k_ptr,
    output_ptr,
    grad_output_ptr,
    lse_ptr,
    attention_sink_ptr,
    grad_query_ptr,
    grad_sink_ptr,
    QUERY_STRIDES,
    SPARSE_KV_STRIDES,
    LOCAL_KV_STRIDES,
    KV_INDICES_STRIDES,
    num_documents,
    LSE_STRIDES,
    H: tl.constexpr,
    S,
    D: tl.constexpr,
    SPARSE_SEQ_LEN,
    TOPK: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CU_SEQLENS: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    NUM_LOCAL_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Accumulate query and sink gradients over both attention branches.

    Local KV is None when WINDOW is 0.
    """
    S = tl.cast(S, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    SPARSE_SEQ_LEN = tl.cast(SPARSE_SEQ_LEN, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    QUERY_STRIDES = offset_strides(QUERY_STRIDES, USE_INT64_OFFSETS)
    SPARSE_KV_STRIDES = offset_strides(SPARSE_KV_STRIDES, USE_INT64_OFFSETS)
    if WINDOW:
        LOCAL_KV_STRIDES = offset_strides(LOCAL_KV_STRIDES, USE_INT64_OFFSETS)
    KV_INDICES_STRIDES = offset_strides(KV_INDICES_STRIDES, USE_INT64_OFFSETS)
    LSE_STRIDES = offset_strides(LSE_STRIDES, USE_INT64_OFFSETS)

    query_block = tl.program_id(0)
    batch_head = tl.program_id(1)
    if USE_INT64_OFFSETS:
        query_block = query_block.to(tl.int64)
        batch_head = batch_head.to(tl.int64)
    head = batch_head % H
    batch = batch_head // H

    offsets_m = query_block * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_d = tl.arange(0, BLOCK_D)
    query_mask = offsets_m < S
    dimension_mask = offsets_d < D
    matrix_mask = query_mask[:, None] & dimension_mask[None, :]

    query = load_bhsd(query_ptr, QUERY_STRIDES, batch, head, offsets_m, offsets_d, matrix_mask)
    output = load_bhsd(output_ptr, QUERY_STRIDES, batch, head, offsets_m, offsets_d, matrix_mask)
    grad_output = load_bhsd(
        grad_output_ptr, QUERY_STRIDES, batch, head, offsets_m, offsets_d, matrix_mask
    )
    lse = tl.load(
        lse_ptr + batch * LSE_STRIDES[0] + head * LSE_STRIDES[1] + offsets_m * LSE_STRIDES[2],
        mask=query_mask,
        other=0.0,
    )
    # Keep both products and the reduction in FP32, not the saved output dtype.
    delta = tl.sum(grad_output.to(tl.float32) * output.to(tl.float32), axis=1)
    grad_query = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)

    candidate_start = 0
    candidate_end = SPARSE_SEQ_LEN
    if HAS_CU_SEQLENS:
        query_start, _, candidate_start, candidate_end = load_document_bounds(
            cu_seqlens_ptr, cu_seqlens_k_ptr, offsets_m, num_documents, S, USE_INT64_OFFSETS
        )

    for selected_slot in tl.range(0, TOPK):
        selected_idx = tl.load(
            kv_indices_ptr
            + batch * KV_INDICES_STRIDES[0]
            + offsets_m * KV_INDICES_STRIDES[1]
            + selected_slot * KV_INDICES_STRIDES[2],
            mask=query_mask,
            other=0,
        )
        valid = query_mask & (selected_idx >= 0) & (selected_idx < candidate_end - candidate_start)
        # Mask local coordinates before adding the document base, including int64 sentinels.
        selected_idx = tl.where(valid, selected_idx, 0) + candidate_start
        sparse_value = load_bhsd(
            sparse_kv_ptr,
            SPARSE_KV_STRIDES,
            batch,
            head,
            selected_idx,
            offsets_d,
            valid[:, None] & dimension_mask[None, :],
        )
        scores = tl.sum(query.to(tl.float32) * sparse_value.to(tl.float32), axis=1) * SCALE
        probabilities = tl.where(valid, tl.exp(scores - lse), 0.0)
        grad_probs = tl.sum(grad_output.to(tl.float32) * sparse_value.to(tl.float32), axis=1)
        grad_scores = probabilities * (grad_probs - delta)
        grad_query += grad_scores[:, None] * sparse_value * SCALE

    if WINDOW:
        first_key = query_block * BLOCK_M - WINDOW + 1
        offsets_n_base = tl.arange(0, BLOCK_N)
        for key_tile in tl.range(0, NUM_LOCAL_TILES):
            local_start = first_key + key_tile * BLOCK_N
            offsets_n = local_start + offsets_n_base
            key_mask = (offsets_n >= 0) & (offsets_n < S)
            local_values = load_bhsd(
                local_kv_ptr,
                LOCAL_KV_STRIDES,
                batch,
                head,
                offsets_n,
                offsets_d,
                key_mask[:, None] & dimension_mask[None, :],
            )
            scores = tl.dot(query, tl.trans(local_values), input_precision="tf32x3") * SCALE
            valid = causal_window_mask(offsets_m, offsets_n, query_mask, key_mask, WINDOW)
            if HAS_CU_SEQLENS:
                valid &= offsets_n[None, :] >= query_start[:, None]

            probabilities = tl.exp(scores - lse[:, None])
            probabilities = tl.where(valid, probabilities, 0.0)
            grad_probabilities = tl.dot(
                grad_output, tl.trans(local_values), input_precision="tf32x3"
            )
            grad_scores = probabilities * (grad_probabilities - delta[:, None])
            grad_query += (
                tl.dot(
                    grad_scores.to(local_values.dtype),
                    local_values,
                    input_precision="tf32x3",
                )
                * SCALE
            )

    store_bhsd(
        grad_query_ptr,
        grad_query,
        QUERY_STRIDES,
        batch,
        head,
        offsets_m,
        offsets_d,
        matrix_mask,
    )

    # Sink gradient
    sink = tl.load(attention_sink_ptr + head)
    sink_probability = tl.where(lse == -float("inf"), 0.0, tl.exp(sink - lse))
    sink_gradient = tl.where(query_mask, -sink_probability * delta, 0.0)
    # Output-owned per-block partials, reduced in a fixed order on the host, keep the
    # sink gradient deterministic; atomics across query blocks would not be.
    tl.store(
        grad_sink_ptr + batch_head * tl.cdiv(S, BLOCK_M) + query_block,
        tl.sum(sink_gradient, axis=0),
    )


@triton.jit(do_not_specialize_on_alignment=["num_documents"])
def _gather_attn_bwd_dlocal_kv(
    query_ptr,
    local_kv_ptr,
    query_rope_ptr,
    local_rope_ptr,
    cu_seqlens_ptr,
    cu_seqlens_k_ptr,
    output_ptr,
    grad_output_ptr,
    lse_ptr,
    grad_local_kv_ptr,
    grad_local_rope_ptr,
    QUERY_STRIDES,
    LOCAL_KV_STRIDES,
    GRAD_LOCAL_KV_STRIDES,
    QUERY_ROPE_STRIDES,
    LOCAL_ROPE_STRIDES,
    GRAD_LOCAL_ROPE_STRIDES,
    num_documents,
    LSE_STRIDES,
    H: tl.constexpr,
    S,
    D: tl.constexpr,
    ROPE_DIM: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CU_SEQLENS: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    NUM_QUERY_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Backward for dKV (local sliding window).

    With ROPE_DIM, key-only query and local RoPE tensors join the scores, and the local RoPE
    receives only dS^T Q_rope.
    """
    S = tl.cast(S, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    QUERY_STRIDES = offset_strides(QUERY_STRIDES, USE_INT64_OFFSETS)
    LOCAL_KV_STRIDES = offset_strides(LOCAL_KV_STRIDES, USE_INT64_OFFSETS)
    GRAD_LOCAL_KV_STRIDES = offset_strides(GRAD_LOCAL_KV_STRIDES, USE_INT64_OFFSETS)
    LSE_STRIDES = offset_strides(LSE_STRIDES, USE_INT64_OFFSETS)
    if ROPE_DIM:
        QUERY_ROPE_STRIDES = offset_strides(QUERY_ROPE_STRIDES, USE_INT64_OFFSETS)
        LOCAL_ROPE_STRIDES = offset_strides(LOCAL_ROPE_STRIDES, USE_INT64_OFFSETS)
        GRAD_LOCAL_ROPE_STRIDES = offset_strides(GRAD_LOCAL_ROPE_STRIDES, USE_INT64_OFFSETS)

    key_block = tl.program_id(0)
    batch_head = tl.program_id(1)
    if USE_INT64_OFFSETS:
        key_block = key_block.to(tl.int64)
        batch_head = batch_head.to(tl.int64)
    head = batch_head % H
    batch = batch_head // H

    offsets_n = key_block * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets_d = tl.arange(0, BLOCK_D)
    key_mask = offsets_n < S
    dimension_mask = offsets_d < D

    local_values = load_bhsd(
        local_kv_ptr,
        LOCAL_KV_STRIDES,
        batch,
        head,
        offsets_n,
        offsets_d,
        key_mask[:, None] & dimension_mask[None, :],
    )
    if ROPE_DIM:
        offsets_rope = tl.arange(0, ROPE_DIM)
        local_rope = load_bhsd(
            local_rope_ptr,
            LOCAL_ROPE_STRIDES,
            batch,
            head,
            offsets_n,
            offsets_rope,
            key_mask[:, None],
        )
        grad_rope = tl.zeros((BLOCK_N, ROPE_DIM), tl.float32)

    if HAS_CU_SEQLENS:
        _, key_end, _, _ = load_document_bounds(
            cu_seqlens_ptr, cu_seqlens_k_ptr, offsets_n, num_documents, S, USE_INT64_OFFSETS
        )

    grad_values = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)
    first_query = key_block * BLOCK_N
    offsets_m_base = tl.arange(0, BLOCK_M)

    for query_tile in tl.range(0, NUM_QUERY_TILES):
        query_start = first_query + query_tile * BLOCK_M
        offsets_m = query_start + offsets_m_base
        query_mask = offsets_m < S
        matrix_mask = query_mask[:, None] & dimension_mask[None, :]
        query = load_bhsd(query_ptr, QUERY_STRIDES, batch, head, offsets_m, offsets_d, matrix_mask)
        scores = tl.dot(query, tl.trans(local_values), input_precision="tf32x3")
        if ROPE_DIM:
            query_rope = load_bhsd(
                query_rope_ptr,
                QUERY_ROPE_STRIDES,
                batch,
                head,
                offsets_m,
                offsets_rope,
                query_mask[:, None],
            )
            scores = tl.dot(query_rope, tl.trans(local_rope), acc=scores, input_precision="tf32x3")
        scores *= SCALE
        output = load_bhsd(
            output_ptr, QUERY_STRIDES, batch, head, offsets_m, offsets_d, matrix_mask
        )
        grad_output = load_bhsd(
            grad_output_ptr, QUERY_STRIDES, batch, head, offsets_m, offsets_d, matrix_mask
        )
        lse = tl.load(
            lse_ptr + batch * LSE_STRIDES[0] + head * LSE_STRIDES[1] + offsets_m * LSE_STRIDES[2],
            mask=query_mask,
            other=0.0,
        )
        delta = tl.sum(grad_output.to(tl.float32) * output.to(tl.float32), axis=1)
        valid = causal_window_mask(offsets_m, offsets_n, query_mask, key_mask, WINDOW)
        if HAS_CU_SEQLENS:
            valid &= offsets_m[:, None] < key_end[None, :]

        probabilities = tl.exp(scores - lse[:, None])
        probabilities = tl.where(valid, probabilities, 0.0)
        grad_probabilities = tl.dot(grad_output, tl.trans(local_values), input_precision="tf32x3")
        # A masked query may have a nonfinite delta from another document.
        grad_scores = tl.where(valid, probabilities * (grad_probabilities - delta[:, None]), 0.0)
        grad_values += tl.dot(
            tl.trans(probabilities.to(grad_output.dtype)),
            grad_output,
            input_precision="tf32x3",
        )
        grad_values += (
            tl.dot(
                tl.trans(grad_scores.to(query.dtype)),
                query,
                input_precision="tf32x3",
            )
            * SCALE
        )
        if ROPE_DIM:
            grad_rope += (
                tl.dot(
                    tl.trans(grad_scores.to(query_rope.dtype)),
                    query_rope,
                    input_precision="tf32x3",
                )
                * SCALE
            )

    store_bhsd(
        grad_local_kv_ptr,
        grad_values,
        GRAD_LOCAL_KV_STRIDES,
        batch,
        head,
        offsets_n,
        offsets_d,
        key_mask[:, None] & dimension_mask[None, :],
    )
    if ROPE_DIM:
        store_bhsd(
            grad_local_rope_ptr,
            grad_rope,
            GRAD_LOCAL_ROPE_STRIDES,
            batch,
            head,
            offsets_n,
            offsets_rope,
            key_mask[:, None],
        )


@triton.jit(do_not_specialize_on_alignment=["num_documents"])
def _gather_attn_bwd_dlocal_kv_tma(
    query_desc,
    local_desc,
    cu_seqlens_ptr,
    cu_seqlens_k_ptr,
    output_desc,
    grad_output_desc,
    lse_ptr,
    grad_local_desc,
    num_documents,
    LSE_STRIDES,
    H: tl.constexpr,
    S,
    D: tl.constexpr,
    WINDOW: tl.constexpr,
    SCALE: tl.constexpr,
    HAS_CU_SEQLENS: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    NUM_QUERY_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """TMA backward for local-KV gradients."""
    S = tl.cast(S, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    LSE_STRIDES = offset_strides(LSE_STRIDES, USE_INT64_OFFSETS)

    # Modified by Unsloth: tile starts (block id x BLOCK_N) are formed at the offset width,
    # and narrowed to int32 only for tensor-map coordinates.
    key_block = tl.program_id(0).to(S.dtype)
    batch_head = tl.program_id(1)
    head = batch_head % H
    batch = batch_head // H

    offsets_n = key_block * BLOCK_N + tl.arange(0, BLOCK_N)
    key_mask = offsets_n < S
    local_values = tl.reshape(
        local_desc.load([batch, head, (key_block * BLOCK_N).to(tl.int32), 0]),
        (BLOCK_N, BLOCK_D),
    )

    if HAS_CU_SEQLENS:
        _, key_end, _, _ = load_document_bounds(
            cu_seqlens_ptr, cu_seqlens_k_ptr, offsets_n, num_documents, S, USE_INT64_OFFSETS
        )

    grad_values = tl.zeros((BLOCK_N, BLOCK_D), tl.float32)
    first_query = key_block * BLOCK_N
    offsets_m_base = tl.arange(0, BLOCK_M)

    for query_tile in tl.range(0, NUM_QUERY_TILES):
        query_start = first_query + query_tile.to(S.dtype) * BLOCK_M
        offsets_m = query_start + offsets_m_base
        query_mask = offsets_m < S
        desc_start = query_start.to(tl.int32)
        query = tl.reshape(
            query_desc.load([batch, head, desc_start, 0]),
            (BLOCK_M, BLOCK_D),
        )
        output = tl.reshape(
            output_desc.load([batch, head, desc_start, 0]),
            (BLOCK_M, BLOCK_D),
        )
        grad_output = tl.reshape(
            grad_output_desc.load([batch, head, desc_start, 0]),
            (BLOCK_M, BLOCK_D),
        )
        lse = tl.load(
            lse_ptr + batch * LSE_STRIDES[0] + head * LSE_STRIDES[1] + offsets_m * LSE_STRIDES[2],
            mask=query_mask,
            other=0.0,
        )
        delta = tl.sum(grad_output.to(tl.float32) * output.to(tl.float32), axis=1)
        valid = causal_window_mask(offsets_m, offsets_n, query_mask, key_mask, WINDOW)
        if HAS_CU_SEQLENS:
            valid &= offsets_m[:, None] < key_end[None, :]

        scores = tl.dot(query, tl.trans(local_values), input_precision="tf32x3") * SCALE
        probabilities = tl.where(valid, tl.exp(scores - lse[:, None]), 0.0)
        grad_probabilities = tl.dot(grad_output, tl.trans(local_values), input_precision="tf32x3")
        # A masked query may have a nonfinite delta from another document.
        grad_scores = tl.where(valid, probabilities * (grad_probabilities - delta[:, None]), 0.0)
        grad_values += tl.dot(
            tl.trans(probabilities.to(grad_output.dtype)),
            grad_output,
            input_precision="tf32x3",
        )
        grad_values += (
            tl.dot(
                tl.trans(grad_scores.to(query.dtype)),
                query,
                input_precision="tf32x3",
            )
            * SCALE
        )

    grad_local_desc.store(
        [batch, head, (key_block * BLOCK_N).to(tl.int32), 0],
        tl.reshape(grad_values, (1, 1, BLOCK_N, BLOCK_D)),
    )


@triton.jit(do_not_specialize_on_alignment=["SPARSE_SEQ_LEN"])
def _gather_attn_bwd_dsparse_kv(
    query_ptr,
    sparse_kv_ptr,
    selected_queries_ptr,
    block_offsets_ptr,
    output_ptr,
    grad_output_ptr,
    lse_ptr,
    grad_sparse_kv_ptr,
    QUERY_STRIDES,
    SPARSE_KV_STRIDES,
    SELECTED_QUERIES_STRIDES,
    BLOCK_OFFSETS_STRIDES,
    LSE_STRIDES,
    GRAD_SPARSE_KV_STRIDES,
    H: tl.constexpr,
    S,
    D: tl.constexpr,
    SPARSE_SEQ_LEN,
    TOPK: tl.constexpr,
    SCALE: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    # Modified by Unsloth: optional key-only RoPE operands, so paired inputs get this
    # output-owned (deterministic) sparse gradient too.
    query_rope_ptr=None,
    sparse_rope_ptr=None,
    grad_sparse_rope_ptr=None,
    QUERY_ROPE_STRIDES=None,
    SPARSE_ROPE_STRIDES=None,
    GRAD_SPARSE_ROPE_STRIDES=None,
    ROPE_DIM: tl.constexpr = 0,
):
    """Compute sparse-KV gradients from an inverted index of selecting queries."""
    S = tl.cast(S, tl.int64 if USE_INT64_OFFSETS else tl.int32)
    QUERY_STRIDES = offset_strides(QUERY_STRIDES, USE_INT64_OFFSETS)
    SPARSE_KV_STRIDES = offset_strides(SPARSE_KV_STRIDES, USE_INT64_OFFSETS)
    SELECTED_QUERIES_STRIDES = offset_strides(SELECTED_QUERIES_STRIDES, USE_INT64_OFFSETS)
    BLOCK_OFFSETS_STRIDES = offset_strides(BLOCK_OFFSETS_STRIDES, USE_INT64_OFFSETS)
    LSE_STRIDES = offset_strides(LSE_STRIDES, USE_INT64_OFFSETS)
    GRAD_SPARSE_KV_STRIDES = offset_strides(GRAD_SPARSE_KV_STRIDES, USE_INT64_OFFSETS)

    sparse_index = tl.program_id(0)
    batch_head = tl.program_id(1)
    head = batch_head % H
    batch = batch_head // H

    offsets_m_base = tl.arange(0, BLOCK_M)
    offsets_d = tl.arange(0, BLOCK_D)
    dot_rows = tl.arange(0, 16)
    dimension_mask = offsets_d < D

    sparse_value = tl.load(
        sparse_kv_ptr
        + batch * SPARSE_KV_STRIDES[0]
        + head * SPARSE_KV_STRIDES[1]
        + sparse_index * SPARSE_KV_STRIDES[2]
        + offsets_d * SPARSE_KV_STRIDES[3],
        mask=dimension_mask,
        other=0.0,
    )
    dot_value = tl.where(
        dot_rows[None, :] == 0,
        sparse_value[:, None],
        0.0,
    )
    grad_value = tl.zeros((16, BLOCK_D), tl.float32)
    if ROPE_DIM:
        QUERY_ROPE_STRIDES = offset_strides(QUERY_ROPE_STRIDES, USE_INT64_OFFSETS)
        SPARSE_ROPE_STRIDES = offset_strides(SPARSE_ROPE_STRIDES, USE_INT64_OFFSETS)
        GRAD_SPARSE_ROPE_STRIDES = offset_strides(GRAD_SPARSE_ROPE_STRIDES, USE_INT64_OFFSETS)
        offsets_rope = tl.arange(0, ROPE_DIM)
        sparse_rope = tl.load(
            sparse_rope_ptr
            + batch * SPARSE_ROPE_STRIDES[0]
            + head * SPARSE_ROPE_STRIDES[1]
            + sparse_index * SPARSE_ROPE_STRIDES[2]
            + offsets_rope * SPARSE_ROPE_STRIDES[3]
        )
        dot_rope = tl.where(dot_rows[None, :] == 0, sparse_rope[:, None], 0.0)
        grad_rope = tl.zeros((16, ROPE_DIM), tl.float32)
    entry_start = tl.load(
        block_offsets_ptr
        + batch * BLOCK_OFFSETS_STRIDES[0]
        + sparse_index * BLOCK_OFFSETS_STRIDES[1]
    )
    entry_end = tl.load(
        block_offsets_ptr
        + batch * BLOCK_OFFSETS_STRIDES[0]
        + (sparse_index + 1) * BLOCK_OFFSETS_STRIDES[1]
    )

    for entry_tile in tl.range(entry_start, entry_end, BLOCK_M):
        entry_offsets = entry_tile + offsets_m_base
        entry_mask = entry_offsets < entry_end
        query_positions = tl.load(
            selected_queries_ptr
            + batch * SELECTED_QUERIES_STRIDES[0]
            + entry_offsets * SELECTED_QUERIES_STRIDES[1],
            mask=entry_mask,
            other=0,
        )
        query_mask = entry_mask & (query_positions >= 0) & (query_positions < S)
        matrix_mask = query_mask[:, None] & dimension_mask[None, :]
        query = load_bhsd(
            query_ptr, QUERY_STRIDES, batch, head, query_positions, offsets_d, matrix_mask
        )
        output = load_bhsd(
            output_ptr, QUERY_STRIDES, batch, head, query_positions, offsets_d, matrix_mask
        )
        grad_output = load_bhsd(
            grad_output_ptr, QUERY_STRIDES, batch, head, query_positions, offsets_d, matrix_mask
        )
        lse = tl.load(
            lse_ptr
            + batch * LSE_STRIDES[0]
            + head * LSE_STRIDES[1]
            + query_positions * LSE_STRIDES[2],
            mask=query_mask,
            other=0.0,
        )
        score_tile = tl.dot(query, dot_value, input_precision="tf32x3")
        if ROPE_DIM:
            query_rope = load_bhsd(
                query_rope_ptr,
                QUERY_ROPE_STRIDES,
                batch,
                head,
                query_positions,
                offsets_rope,
                query_mask[:, None],
            )
            score_tile = tl.dot(query_rope, dot_rope, acc=score_tile, input_precision="tf32x3")
        scores = tl.sum(score_tile * (dot_rows[None, :] == 0), axis=1) * SCALE
        grad_probability_tile = tl.dot(grad_output, dot_value, input_precision="tf32x3")
        grad_probabilities = tl.sum(grad_probability_tile * (dot_rows[None, :] == 0), axis=1)
        delta = tl.sum(grad_output.to(tl.float32) * output.to(tl.float32), axis=1)
        probabilities = tl.where(query_mask, tl.exp(scores - lse), 0.0)
        grad_scores = probabilities * (grad_probabilities - delta)
        combined_weights = cat_vectors(probabilities, grad_scores * SCALE)
        combined_values = cat_rows(grad_output, query)
        combined_weight_tile = tl.where(
            dot_rows[:, None] == 0,
            combined_weights[None, :],
            0.0,
        )
        grad_value = tl.dot(
            combined_weight_tile.to(query.dtype),
            combined_values,
            acc=grad_value,
            input_precision="tf32x3",
        )
        if ROPE_DIM:
            score_weight_tile = tl.where(dot_rows[:, None] == 0, grad_scores[None, :], 0.0)
            grad_rope = tl.dot(
                score_weight_tile.to(query_rope.dtype),
                query_rope,
                acc=grad_rope,
                input_precision="tf32x3",
            )

    tl.store(
        grad_sparse_kv_ptr
        + batch * GRAD_SPARSE_KV_STRIDES[0]
        + head * GRAD_SPARSE_KV_STRIDES[1]
        + sparse_index * GRAD_SPARSE_KV_STRIDES[2]
        + offsets_d * GRAD_SPARSE_KV_STRIDES[3],
        tl.sum(grad_value * (dot_rows[:, None] == 0), axis=0),
        mask=dimension_mask,
    )
    if ROPE_DIM:
        tl.store(
            grad_sparse_rope_ptr
            + batch * GRAD_SPARSE_ROPE_STRIDES[0]
            + head * GRAD_SPARSE_ROPE_STRIDES[1]
            + sparse_index * GRAD_SPARSE_ROPE_STRIDES[2]
            + offsets_rope * GRAD_SPARSE_ROPE_STRIDES[3],
            tl.sum(grad_rope * (dot_rows[:, None] == 0), axis=0) * SCALE,
        )


_BWD_DLOCAL_KV_TMA = TritonTuner(
    _gather_attn_bwd_dlocal_kv_tma,
    [
        triton.Config({}, num_warps=num_warps, num_stages=num_stages)
        for num_warps in (4, 8)
        for num_stages in (1, 3)
    ],
    # The fixed tile changes the winner, so it is part of the key.
    key=tuning_key("query_desc", "H", "D", "WINDOW", "HAS_CU_SEQLENS", "BLOCK_M", "BLOCK_N"),
)
# Modified by Unsloth: byte budget for one chunk of per-head sparse-KV partial gradients.
_PARTIALS_BUDGET = 1 << 30


# Modified by Unsloth: heads per partials chunk. H is a constexpr and a tuning key of
# _BWD_DSPARSE_KV, so a chunk taken straight from the budget would compile new kernels for
# almost every sequence length. A power of two (rounded down, so still within the budget)
# keeps H to O(log2 heads) values: the chunk and the last chunk's remainder.
def _head_chunk(heads, row_bytes):
    chunk = max(1, min(heads, _PARTIALS_BUDGET // max(row_bytes, 1)))
    return heads if chunk == heads else 1 << (chunk.bit_length() - 1)

_BWD_DSPARSE_KV = TritonTuner(
    _gather_attn_bwd_dsparse_kv,
    [
        triton.Config({"BLOCK_M": block_m}, num_warps=num_warps, num_stages=num_stages)
        for block_m in (16, 32, 64)
        for num_warps in (4, 8)
        for num_stages in (1, 3)
    ],
    # Modified by Unsloth: RoPE width changes the kernel, so it is part of the key.
    key=tuning_key("query_ptr", "H", "D", "TOPK", "ROPE_DIM"),
    prune=prune_wide_backward_configs,
)


# No stride tuple here scales with S, so unlike the attention kernels S is runtime too.
@triton.jit(do_not_specialize_on_alignment=["num_documents", "S"])
def _index_query_map_keys(
    kv_indices_ptr,
    sort_keys_ptr,
    cu_seqlens_ptr,
    cu_seqlens_k_ptr,
    num_documents,
    stride_b,
    stride_s,
    stride_k,
    S,
    TOPK: tl.constexpr,
    USE_INT64_OFFSETS: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Form packed global sort keys without changing attention's document-local indices."""
    strides = offset_strides((stride_b, stride_s, stride_k), USE_INT64_OFFSETS)
    # Modified by Unsloth: query positions and selection tiles share grid X (grid Y stops at
    # 65535, which ceil(TOPK / BLOCK_K) can pass).
    num_tiles: tl.constexpr = (TOPK + BLOCK_K - 1) // BLOCK_K
    program = tl.program_id(0)
    batch = tl.program_id(1)
    if USE_INT64_OFFSETS:
        program = program.to(tl.int64)
        batch = batch.to(tl.int64)
    query_position = program // num_tiles
    tile = program % num_tiles
    row = batch * S + query_position
    slots = tile * BLOCK_K + tl.arange(0, BLOCK_K)
    _, _, candidate_start, candidate_end = load_document_bounds(
        cu_seqlens_ptr, cu_seqlens_k_ptr, query_position, num_documents, S, USE_INT64_OFFSETS
    )
    indices = tl.load(
        kv_indices_ptr + ptr_offset((batch, query_position, slots), strides),
        mask=slots < TOPK,
        other=-1,
    )
    valid = (indices >= 0) & (indices < candidate_end - candidate_start)
    indices = tl.where(valid, indices, 0) + candidate_start
    tl.store(sort_keys_ptr + row * TOPK + slots, tl.where(valid, indices, -1), slots < TOPK)


# Modified by Unsloth: CUDA torch.sort rejects dimensions over INT_MAX; chunk bounds temporaries.
_SORT_MAX_ELEMENTS = 2**31 - 1
_REVERSE_MAP_CHUNK = 2**27


# Modified by Unsloth: reverse map for rows longer than one torch.sort call accepts.
def _build_index_query_map_chunked(
    sort_keys: torch.Tensor,
    sparse_seq_len: int,
    topk: int,
    offset_dtype: torch.dtype,
    chunk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-pass stable counting placement: same CSR offsets and per-block query lists as a
    stable sort. Buckets: 0 unused (negative), key + 1 in pool, sparse_seq_len + 1 out of pool."""
    batch, total = sort_keys.shape
    device = sort_keys.device
    bucket_ids = torch.arange(sparse_seq_len + 3, device=device, dtype=sort_keys.dtype)

    def sorted_chunk(row, start):
        keys = row[start : start + chunk].clamp(-1, sparse_seq_len) + 1
        sorted_keys, order = torch.sort(keys, stable=True)
        starts = torch.searchsorted(sorted_keys, bucket_ids)
        return sorted_keys, order, starts

    selected_queries = torch.empty((batch, total), device=device, dtype=torch.int32)
    block_offsets = torch.empty((batch, sparse_seq_len + 1), device=device, dtype=offset_dtype)
    for b in range(batch):
        row = sort_keys[b]
        selected_row = selected_queries[b]
        counts = torch.zeros(sparse_seq_len + 2, device=device, dtype=torch.int64)
        for start in range(0, total, chunk):
            starts = sorted_chunk(row, start)[2]
            counts += starts[1:] - starts[:-1]
        cursor = torch.cumsum(counts, 0) - counts
        block_offsets[b].copy_(cursor[1:])
        for start in range(0, total, chunk):
            sorted_keys, order, starts = sorted_chunk(row, start)
            ranks = torch.arange(order.numel(), device=device) - starts[sorted_keys]
            selected_row[cursor[sorted_keys] + ranks] = torch.div(
                order + start, topk, rounding_mode="floor"
            ).to(torch.int32)
            cursor += starts[1:] - starts[:-1]
    return selected_queries, block_offsets


def _build_index_query_map(
    kv_indices: torch.Tensor,
    sparse_seq_len: int,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Invert raw query-major selections into global block-major query lists (CSR format)."""
    batch, seq_len, topk = kv_indices.shape
    # Modified by Unsloth: the CSR offsets reach seq_len * topk, so they widen to int64 at
    # 2**31 entries (Qwen4 QSA pads topk 2051 to 4096: about 524k tokens) instead of wrapping.
    offset_dtype = query_map_offset_dtype(seq_len, topk)
    if seq_len == 0 or topk == 0:
        selected_queries = torch.empty(batch, 0, device=kv_indices.device, dtype=torch.int32)
        block_offsets = torch.zeros(
            batch, sparse_seq_len + 1, device=kv_indices.device, dtype=offset_dtype
        )
        return selected_queries, block_offsets

    if cu_seqlens is not None:
        # This workspace belongs only to the reverse map, not the attention inputs or tape.
        sort_keys = kv_indices.new_empty((batch, seq_len * topk))
        _index_query_map_keys[(seq_len * triton.cdiv(topk, 256), batch)](
            kv_indices,
            sort_keys,
            cu_seqlens,
            cu_seqlens_k,
            cu_seqlens.numel() - 1,
            *kv_indices.stride(),
            S=seq_len,
            TOPK=topk,
            USE_INT64_OFFSETS=requires_int64_offsets(
                kv_indices, sort_keys, cu_seqlens, cu_seqlens_k
            ),
            BLOCK_K=256,
            num_warps=4,
        )
    else:
        sort_keys = kv_indices.flatten(1)
    # Modified by Unsloth: rows past INT_MAX (where offsets widen) cannot go through torch.sort.
    if sort_keys.shape[-1] > _SORT_MAX_ELEMENTS:
        return _build_index_query_map_chunked(
            sort_keys, sparse_seq_len, topk, offset_dtype, _REVERSE_MAP_CHUNK
        )
    sorted_indices, sorted_entries = torch.sort(sort_keys, dim=-1)
    selected_queries = torch.div(sorted_entries, topk, rounding_mode="floor").to(torch.int32)
    block_ids = torch.arange(
        sparse_seq_len + 1, device=kv_indices.device, dtype=sorted_indices.dtype
    )
    block_ids = block_ids.unsqueeze(0).expand(batch, -1).contiguous()
    # Searching [0, sparse_seq_len] excludes negative and out-of-pool entries in either mode.
    block_offsets = torch.searchsorted(sorted_indices, block_ids).to(offset_dtype)
    return selected_queries.contiguous(), block_offsets.contiguous()


# Preferred first; later entries fit smaller shared memory (e.g. SM80, or SM86 at D=256).
# Software-pipelined query tiles make the local-KV gradient the largest consumer.
GENERIC_DQ_TILES = (
    TileConfig(64, 32, 8, 3, shared_rows=208, tmem_cols=512),
    TileConfig(64, 32, 8, 2, shared_rows=192, tmem_cols=512),
    TileConfig(32, 32, 4, 2, shared_rows=112),
    TileConfig(16, 16, 4, 1, shared_rows=64),
)
GENERIC_DLOCAL_KV_TILES = (
    TileConfig(64, 32, 8, 3, shared_rows=484, tmem_cols=512),
    TileConfig(64, 32, 8, 2, shared_rows=290, tmem_cols=512),
    TileConfig(32, 32, 4, 2, shared_rows=177),
    TileConfig(16, 16, 4, 1, shared_rows=68),
)


def _launch_backward(
    query: torch.Tensor,
    sparse_kv: torch.Tensor,
    local_kv: torch.Tensor | None,
    kv_indices: torch.Tensor,
    selected_queries: torch.Tensor | None,
    block_offsets: torch.Tensor | None,
    attention_sink: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    cu_seqlens_k: torch.Tensor | None,
    output: torch.Tensor,
    lse: torch.Tensor,
    grad_output: torch.Tensor,
    sliding_window_size: int,
    share_kv: bool,
    scale: float,
    *,
    query_rope: torch.Tensor | None = None,
    sparse_rope: torch.Tensor | None = None,
    local_rope: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor,
]:
    """Launch backward kernels for gather attention.

    Returns ``(dq, dsparse, dlocal, dq_rope, dsparse_rope, dlocal_rope, dsink)``; a gradient
    is None exactly when its input is. Key-only RoPE runs only on the shared-KV schedule.
    Its reverse query map may be None and is built here when deterministic sparse gradients
    need it.
    """
    if query_rope is not None and query_rope.shape[-1] == 0:
        # Zero-width RoPE adds nothing to the scores; its gradients are empty.
        grads = _launch_backward(
            query,
            sparse_kv,
            local_kv,
            kv_indices,
            selected_queries,
            block_offsets,
            attention_sink,
            cu_seqlens,
            cu_seqlens_k,
            output,
            lse,
            grad_output,
            sliding_window_size,
            share_kv,
            scale,
        )
        kv_heads = 1 if share_kv else query.shape[1]
        rope_grads = (
            None if rope is None else rope.new_empty((*rope.shape[:1], heads, *rope.shape[2:]))
            for rope, heads in (
                (query_rope, query_rope.shape[1]),
                (sparse_rope, kv_heads),
                (local_rope, kv_heads),
            )
        )
        return (*grads[:3], *rope_grads, grads[-1])

    batch, heads, seq_len, head_dim = query.shape
    sparse_seq_len = sparse_kv.shape[2]
    topk = kv_indices.shape[-1]
    window = sliding_window_size
    kv_heads = 1 if share_kv else heads
    rope_dim = 0 if query_rope is None else query_rope.shape[-1]
    block_d = max(16, triton.next_power_of_2(head_dim))
    # Output and grad_output reuse the contiguous query strides.
    output = output.contiguous()
    grad_output = grad_output.contiguous()
    if query_rope is not None:
        query_rope = query_rope.contiguous()
    # Kernels never read local tensors without a window; return zeros in the KV-head shape.
    kernel_local_kv = local_kv if window else None
    kernel_local_rope = local_rope if window else None

    def zero_local_grad(tensor: torch.Tensor | None) -> torch.Tensor | None:
        return None if tensor is None else tensor.new_zeros((batch, kv_heads, *tensor.shape[2:]))

    grad_query = torch.empty_like(query)
    grad_query_rope = None if query_rope is None else torch.empty_like(query_rope)
    # Shared KV needs one partial gradient per query head before this launcher sums them.
    grad_local_kv = local_kv.new_empty(local_kv.shape) if window else zero_local_grad(local_kv)
    grad_local_rope = (
        local_rope.new_empty(local_rope.shape)
        if window and rope_dim
        else zero_local_grad(local_rope)
    )

    has_cu_seqlens = cu_seqlens is not None
    num_documents = cu_seqlens.numel() - 1 if has_cu_seqlens else 0
    use_int64_offsets = requires_int64_offsets(
        query,
        sparse_kv,
        kernel_local_kv,
        query_rope,
        sparse_rope,
        kernel_local_rope,
        kv_indices,
        selected_queries,
        block_offsets,
        output,
        grad_output,
        lse,
        grad_local_kv if window else None,
        grad_local_rope if window else None,
        cu_seqlens,
        cu_seqlens_k,
    )

    # Zero head strides share values; share_kv also requests the final head reduction.
    use_shared_schedule = share_kv and can_use_shared_kv_schedule(
        query, sparse_kv, kernel_local_kv, window, query_rope, sparse_rope, kernel_local_rope
    )
    if rope_dim and not use_shared_schedule:
        raise ValueError(ROPE_REQUIREMENTS)
    if use_shared_schedule:
        # Modified by Unsloth: at least 16 head rows (tl.dot's minimum M); rows past H are masked.
        block_h = 16 if head_dim == 512 else max(16, min(32, triton.next_power_of_2(heads)))
        block_k = 16 if head_dim == 512 else max(16, min(64, triton.next_power_of_2(topk)))
        grad_sink_partials = torch.empty(
            batch, heads, seq_len, device=query.device, dtype=torch.float32
        )
        BWD_DQ_SHARED[(seq_len, batch, triton.cdiv(heads, block_h))](
            query,
            sparse_kv,
            kernel_local_kv,
            query_rope,
            sparse_rope,
            kernel_local_rope,
            kv_indices,
            cu_seqlens,
            cu_seqlens_k,
            output,
            grad_output,
            lse,
            attention_sink,
            grad_query,
            grad_query_rope,
            grad_sink_partials,
            QUERY_STRIDES=query.stride(),
            SPARSE_KV_STRIDES=sparse_kv.stride(),
            LOCAL_KV_STRIDES=optional_strides(kernel_local_kv),
            QUERY_ROPE_STRIDES=optional_strides(query_rope),
            SPARSE_ROPE_STRIDES=optional_strides(sparse_rope),
            LOCAL_ROPE_STRIDES=optional_strides(kernel_local_rope),
            KV_INDICES_STRIDES=kv_indices.stride(),
            num_documents=num_documents,
            LSE_STRIDES=lse.stride(),
            GRAD_SINK_PARTIALS_STRIDES=grad_sink_partials.stride(),
            H=heads,
            S=seq_len,
            D=head_dim,
            ROPE_DIM=rope_dim,
            SPARSE_SEQ_LEN=sparse_seq_len,
            TOPK=topk,
            WINDOW=window,
            SCALE=scale,
            HAS_CU_SEQLENS=has_cu_seqlens,
            USE_INT64_OFFSETS=use_int64_offsets,
            BLOCK_H=block_h,
            BLOCK_K=block_k,
            BLOCK_D=block_d,
        )
    else:
        # Full-width D=512 operands otherwise exceed per-block shared-memory limits.
        block_m, block_n, num_warps, num_stages, *_ = (
            TileConfig(16, 16, 4, 1)
            if head_dim == 512
            else select_tiles(GENERIC_DQ_TILES, block_d, query.element_size(), query.device)
        )
        num_local_key_tiles = triton.cdiv(window + block_m - 1, block_n) if window else 0
        grad_sink_partials = torch.empty(
            batch,
            heads,
            triton.cdiv(seq_len, block_m),
            device=query.device,
            dtype=torch.float32,
        )
        _gather_attn_bwd_dq[(triton.cdiv(seq_len, block_m), batch * heads)](
            query,
            sparse_kv,
            kernel_local_kv,
            kv_indices,
            cu_seqlens,
            cu_seqlens_k,
            output,
            grad_output,
            lse,
            attention_sink,
            grad_query,
            grad_sink_partials,
            QUERY_STRIDES=query.stride(),
            SPARSE_KV_STRIDES=sparse_kv.stride(),
            LOCAL_KV_STRIDES=optional_strides(kernel_local_kv),
            KV_INDICES_STRIDES=kv_indices.stride(),
            num_documents=num_documents,
            LSE_STRIDES=lse.stride(),
            H=heads,
            S=seq_len,
            D=head_dim,
            SPARSE_SEQ_LEN=sparse_seq_len,
            TOPK=topk,
            WINDOW=window,
            SCALE=scale,
            HAS_CU_SEQLENS=has_cu_seqlens,
            USE_INT64_OFFSETS=use_int64_offsets,
            NUM_LOCAL_TILES=num_local_key_tiles,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_D=block_d,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    grad_sink_fp32 = grad_sink_partials.sum(dim=(0, 2))

    if window:
        # Key-only RoPE adds a second operand tile; size the tiles for both.
        block_m, block_n, num_warps, num_stages, *_ = (
            TileConfig(16, 16, 4, 1)
            if head_dim == 512
            else select_tiles(
                GENERIC_DLOCAL_KV_TILES, block_d + rope_dim, query.element_size(), query.device
            )
        )
        num_local_query_tiles = triton.cdiv(window + block_n - 1, block_m)
        local_grid = (triton.cdiv(seq_len, block_n), batch * heads)
        if not rope_dim and all(map(can_use_tma, (query, local_kv, grad_output))):
            query_desc = TensorDescriptor.from_tensor(query, [1, 1, block_m, block_d])
            local_desc = TensorDescriptor.from_tensor(local_kv, [1, 1, block_n, block_d])
            output_desc = TensorDescriptor.from_tensor(output, [1, 1, block_m, block_d])
            grad_output_desc = TensorDescriptor.from_tensor(grad_output, [1, 1, block_m, block_d])
            grad_local_desc = TensorDescriptor.from_tensor(grad_local_kv, [1, 1, block_n, block_d])
            _BWD_DLOCAL_KV_TMA[local_grid](
                query_desc,
                local_desc,
                cu_seqlens,
                cu_seqlens_k,
                output_desc,
                grad_output_desc,
                lse,
                grad_local_desc,
                num_documents=num_documents,
                LSE_STRIDES=lse.stride(),
                H=heads,
                S=seq_len,
                D=head_dim,
                WINDOW=window,
                SCALE=scale,
                HAS_CU_SEQLENS=has_cu_seqlens,
                USE_INT64_OFFSETS=use_int64_offsets,
                NUM_QUERY_TILES=num_local_query_tiles,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_D=block_d,
            )
        else:
            _gather_attn_bwd_dlocal_kv[local_grid](
                query,
                local_kv,
                query_rope,
                kernel_local_rope,
                cu_seqlens,
                cu_seqlens_k,
                output,
                grad_output,
                lse,
                grad_local_kv,
                grad_local_rope if rope_dim else None,
                QUERY_STRIDES=query.stride(),
                LOCAL_KV_STRIDES=local_kv.stride(),
                GRAD_LOCAL_KV_STRIDES=grad_local_kv.stride(),
                QUERY_ROPE_STRIDES=optional_strides(query_rope),
                LOCAL_ROPE_STRIDES=optional_strides(kernel_local_rope),
                GRAD_LOCAL_ROPE_STRIDES=optional_strides(grad_local_rope) if rope_dim else None,
                num_documents=num_documents,
                LSE_STRIDES=lse.stride(),
                H=heads,
                S=seq_len,
                D=head_dim,
                ROPE_DIM=rope_dim,
                WINDOW=window,
                SCALE=scale,
                HAS_CU_SEQLENS=has_cu_seqlens,
                USE_INT64_OFFSETS=use_int64_offsets,
                NUM_QUERY_TILES=num_local_query_tiles,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_D=block_d,
                num_warps=num_warps,
                num_stages=num_stages,
            )

    grad_sparse_rope = None
    if topk == 0 or sparse_seq_len == 0:
        grad_sparse_kv = sparse_kv.new_zeros((batch, kv_heads, sparse_seq_len, head_dim))
        if sparse_rope is not None:
            grad_sparse_rope = sparse_rope.new_zeros((batch, kv_heads, sparse_seq_len, rope_dim))
    # Modified by Unsloth: key-only RoPE also takes the deterministic branch below, and so do
    # selections whose atomic grid Z (head tiles x selection tiles, tiles >= 16) passes CUDA's 65535.
    elif (
        use_shared_schedule
        and not torch.are_deterministic_algorithms_enabled()
        and triton.cdiv(heads, 16) * triton.cdiv(topk, 16) <= 65535
    ):
        grad_sparse_kv_fp32 = torch.zeros(
            batch, 1, sparse_seq_len, head_dim, device=sparse_kv.device, dtype=torch.float32
        )
        grad_sparse_rope_fp32 = (
            torch.zeros(
                batch, 1, sparse_seq_len, rope_dim, device=sparse_kv.device, dtype=torch.float32
            )
            if rope_dim
            else None
        )
        sparse_grid = lambda meta: (
            seq_len,
            batch,
            triton.cdiv(heads, meta["BLOCK_H"]) * triton.cdiv(topk, meta["BLOCK_K"]),
        )
        BWD_DSPARSE_KV_SHARED_ATOMIC[sparse_grid](
            query,
            sparse_kv,
            query_rope,
            sparse_rope,
            kv_indices,
            cu_seqlens,
            cu_seqlens_k,
            output,
            grad_output,
            lse,
            grad_sparse_kv_fp32,
            grad_sparse_rope_fp32,
            QUERY_STRIDES=query.stride(),
            SPARSE_KV_STRIDES=sparse_kv.stride(),
            QUERY_ROPE_STRIDES=optional_strides(query_rope),
            SPARSE_ROPE_STRIDES=optional_strides(sparse_rope),
            KV_INDICES_STRIDES=kv_indices.stride(),
            num_documents=num_documents,
            LSE_STRIDES=lse.stride(),
            GRAD_SPARSE_KV_STRIDES=grad_sparse_kv_fp32.stride(),
            GRAD_SPARSE_ROPE_STRIDES=optional_strides(grad_sparse_rope_fp32),
            H=heads,
            S=seq_len,
            D=head_dim,
            ROPE_DIM=rope_dim,
            SPARSE_SEQ_LEN=sparse_seq_len,
            TOPK=topk,
            SCALE=scale,
            HAS_CU_SEQLENS=has_cu_seqlens,
            USE_INT64_OFFSETS=use_int64_offsets,
            BLOCK_D=block_d,
        )
        grad_sparse_kv = grad_sparse_kv_fp32.to(sparse_kv.dtype)
        if rope_dim:
            grad_sparse_rope = grad_sparse_rope_fp32.to(sparse_rope.dtype)
    else:
        if selected_queries is None or block_offsets is None:
            # Modified by Unsloth: forwards that chose the atomic schedule do not save the reverse map.
            selected_queries, block_offsets = _build_index_query_map(
                kv_indices, sparse_seq_len, cu_seqlens, cu_seqlens_k
            )
        assert selected_queries is not None and block_offsets is not None
        # The shared CSR schedule flattens heads x query rows into a large D-wide tile.
        # Use the per-head output-owned kernel for deterministic D=512 gradients instead;
        # it also owns the RoPE gradients.
        if use_shared_schedule and head_dim != 512 and not rope_dim:
            grad_sparse_kv_partials = torch.zeros(
                sparse_kv.shape,
                device=sparse_kv.device,
                dtype=sparse_kv.dtype,
            )
            sparse_kernel = BWD_DSPARSE_KV_SHARED
            sparse_grid = lambda meta: (
                sparse_seq_len,
                batch,
                triton.cdiv(heads, meta["BLOCK_H"]),
            )
        else:
            sparse_kernel = _BWD_DSPARSE_KV
            sparse_grid = None

        def launch_sparse(h0, h1, grad_partials, grad_rope_partials):
            # Heads h0:h1 (all of them for the shared CSR kernel); output and grad_output share
            # the query strides, and the KV operands are broadcast across heads.
            args = {}
            if grad_rope_partials is not None:
                args = dict(
                    query_rope_ptr=query_rope[:, h0:h1],
                    sparse_rope_ptr=sparse_rope[:, h0:h1],
                    grad_sparse_rope_ptr=grad_rope_partials,
                    QUERY_ROPE_STRIDES=query_rope.stride(),
                    SPARSE_ROPE_STRIDES=sparse_rope.stride(),
                    GRAD_SPARSE_ROPE_STRIDES=grad_rope_partials.stride(),
                    ROPE_DIM=rope_dim,
                )
            elif sparse_kernel is _BWD_DSPARSE_KV:
                args = {"ROPE_DIM": 0}
            grid = sparse_grid if sparse_grid is not None else (sparse_seq_len, batch * (h1 - h0))
            sparse_kernel[grid](
                query[:, h0:h1],
                sparse_kv[:, h0:h1],
                selected_queries,
                block_offsets,
                output[:, h0:h1],
                grad_output[:, h0:h1],
                lse[:, h0:h1],
                grad_partials,
                QUERY_STRIDES=query.stride(),
                SPARSE_KV_STRIDES=sparse_kv.stride(),
                SELECTED_QUERIES_STRIDES=selected_queries.stride(),
                BLOCK_OFFSETS_STRIDES=block_offsets.stride(),
                LSE_STRIDES=lse.stride(),
                GRAD_SPARSE_KV_STRIDES=grad_partials.stride(),
                H=h1 - h0,
                S=seq_len,
                D=head_dim,
                SPARSE_SEQ_LEN=sparse_seq_len,
                TOPK=topk,
                SCALE=scale,
                USE_INT64_OFFSETS=use_int64_offsets
                or requires_int64_offsets(
                    grad_partials, grad_rope_partials, selected_queries, block_offsets
                ),
                BLOCK_D=block_d,
                **args,
            )

        if sparse_grid is not None:
            launch_sparse(0, heads, grad_sparse_kv_partials, None)
            grad_sparse_kv = (
                grad_sparse_kv_partials.sum(dim=1, keepdim=True)
                if share_kv
                else grad_sparse_kv_partials
            )
        else:
            # Modified by Unsloth: per-head partials (FP32 with RoPE, summed before rounding). Under
            # shared KV they run in head chunks of at most _PARTIALS_BUDGET bytes (a power of two
            # heads, see _head_chunk), reduced in FP32, so long contexts at many heads do not
            # allocate heads x sparse rows x width at once.
            partial_dtype = torch.float32 if rope_dim else sparse_kv.dtype
            row_bytes = batch * sparse_seq_len * (
                head_dim * torch.empty((), dtype=partial_dtype).element_size() + rope_dim * 4
            )
            chunk = heads if not share_kv else _head_chunk(heads, row_bytes)

            def partials(h0, h1):
                kv = torch.empty(
                    (batch, h1 - h0, sparse_seq_len, head_dim),
                    device=sparse_kv.device,
                    dtype=partial_dtype,
                )
                rope = None
                if rope_dim:
                    rope = torch.empty(
                        (batch, h1 - h0, sparse_seq_len, rope_dim),
                        device=sparse_rope.device,
                        dtype=torch.float32,
                    )
                launch_sparse(h0, h1, kv, rope)
                return kv, rope

            if chunk == heads:
                kv, rope = partials(0, heads)
                grad_sparse_kv = kv.sum(dim=1, keepdim=True) if share_kv else kv
                if rope_dim:
                    grad_sparse_rope = rope.sum(dim=1, keepdim=True).to(sparse_rope.dtype)
            else:
                grad_sparse_kv = torch.zeros(
                    (batch, 1, sparse_seq_len, head_dim), device=sparse_kv.device, dtype=torch.float32
                )
                grad_rope_fp32 = (
                    torch.zeros(
                        (batch, 1, sparse_seq_len, rope_dim), device=sparse_kv.device, dtype=torch.float32
                    )
                    if rope_dim
                    else None
                )
                for h0 in range(0, heads, chunk):
                    kv, rope = partials(h0, min(heads, h0 + chunk))
                    grad_sparse_kv += kv.sum(dim=1, keepdim=True, dtype=torch.float32)
                    if rope_dim:
                        grad_rope_fp32 += rope.sum(dim=1, keepdim=True)
                    del kv, rope
                if rope_dim:
                    grad_sparse_rope = grad_rope_fp32.to(sparse_rope.dtype)
        grad_sparse_kv = grad_sparse_kv.to(sparse_kv.dtype)

    if share_kv and window:
        grad_local_kv = grad_local_kv.sum(dim=1, keepdim=True)
        if rope_dim:
            grad_local_rope = grad_local_rope.sum(dim=1, keepdim=True)

    return (
        grad_query,
        grad_sparse_kv,
        grad_local_kv,
        grad_query_rope,
        grad_sparse_rope,
        grad_local_rope,
        grad_sink_fp32.to(attention_sink.dtype),
    )
