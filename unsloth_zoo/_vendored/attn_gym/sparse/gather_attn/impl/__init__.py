"""Autograd integration for graph-specialized gather-attention backends."""


# Modified by Unsloth: postponed annotations so the PEP 604 unions import on Python 3.9.
from __future__ import annotations
from itertools import repeat

import torch
from torch import Tensor

from .ops import _gather_attn_bwd_op, _gather_attn_fwd_op


class _GatherAttnFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        query: Tensor,
        sparse_kv: Tensor,
        local_kv: Tensor | None,
        kv_indices: Tensor,
        attention_sink: Tensor | None,
        cu_seqlens: Tensor | None,
        cu_seqlens_k: Tensor | None,
        sliding_window_size: int,
        share_kv: bool,
        scale: float,
        backend: str,
        bwd_recompute_p: bool,
        query_rope: Tensor | None,
        sparse_rope: Tensor | None,
        local_rope: Tensor | None,
    ) -> tuple[Tensor, Tensor]:
        output, lse, state = _gather_attn_fwd_op(
            query,
            sparse_kv,
            local_kv,
            kv_indices,
            attention_sink,
            cu_seqlens,
            cu_seqlens_k,
            sliding_window_size,
            share_kv,
            scale,
            True,
            backend,
            bwd_recompute_p,
            query_rope,
            sparse_rope,
            local_rope,
        )
        ctx.save_for_backward(
            query,
            sparse_kv,
            local_kv,
            kv_indices,
            attention_sink,
            cu_seqlens,
            cu_seqlens_k,
            output,
            lse,
            query_rope,
            sparse_rope,
            local_rope,
            *state,
        )
        ctx.options = (sliding_window_size, share_kv, scale, backend, bwd_recompute_p)
        ctx.mark_non_differentiable(lse)
        return output, lse

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output: Tensor, grad_lse: Tensor):
        (
            query,
            sparse_kv,
            local_kv,
            kv_indices,
            attention_sink,
            cu_seqlens,
            cu_seqlens_k,
            output,
            lse,
            query_rope,
            sparse_rope,
            local_rope,
            *state,
        ) = ctx.saved_tensors
        dq, ds, dl, dqr, dsr, dlr, dsink = _gather_attn_bwd_op(
            query,
            sparse_kv,
            local_kv,
            kv_indices,
            state,
            attention_sink,
            cu_seqlens,
            cu_seqlens_k,
            output,
            lse,
            grad_output,
            *ctx.options,
            query_rope,
            sparse_rope,
            local_rope,
        )
        return dq, ds, dl, None, dsink, None, None, None, None, None, None, None, dqr, dsr, dlr


def gather_attn(
    query: Tensor,
    local_kv: Tensor | None,
    sparse_kv: Tensor,
    kv_indices: Tensor,
    attention_sink: Tensor | None,
    cu_seqlens: Tensor | None,
    cu_seqlens_k: Tensor | None,
    sliding_window_size: int,
    share_kv: bool,
    *,
    scale: float,
    backend: str,
    bwd_recompute_p: bool = True,
    query_rope: Tensor | None = None,
    sparse_rope: Tensor | None = None,
    local_rope: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Flatten independent operands into one common opaque operator contract."""
    batch, heads = query.shape[:2]
    # Modified by Unsloth: CUDA grid Y and Z stop at 65535 and the Triton launches put
    # batch * heads (or batch) there, so large batches run in slabs (see below).
    grid_yz_limit = 65535
    triton_work = backend == "triton" and (sliding_window_size or kv_indices.shape[-1])
    if triton_work:
        if heads > grid_yz_limit:
            raise ValueError(
                "Triton gather_attn supports at most 65535 query heads (CUDA grid Y/Z limit); "
                "use impl='reference' for larger head counts."
            )
        query = query.contiguous()
    kv_indices = kv_indices.contiguous()
    if attention_sink is not None:
        attention_sink = attention_sink.contiguous()
    batched = (query, sparse_kv, local_kv, kv_indices, query_rope, sparse_rope, local_rope)
    shared = (attention_sink, cu_seqlens, cu_seqlens_k)
    options = (sliding_window_size, share_kv, scale, backend, bwd_recompute_p)
    requires_grad = torch.is_grad_enabled() and any(
        tensor is not None and tensor.requires_grad for tensor in (*batched, *shared)
    )
    if requires_grad:
        # Distinct views avoid duplicate HOP inputs while preserving leaf accumulation.
        batched = tuple(None if tensor is None else tensor.view_as(tensor) for tensor in batched)
        shared = tuple(None if tensor is None else tensor.view_as(tensor) for tensor in shared)

    def run(slab, shared):
        q, sparse, local, indices, *ropes = slab
        tensors = (q, sparse, local, indices, *shared)
        if requires_grad:
            return _GatherAttnFunction.apply(*tensors, *options, *ropes)
        output, lse, _ = _gather_attn_fwd_op(
            *tensors,
            sliding_window_size,
            share_kv,
            scale,
            False,
            backend,
            bwd_recompute_p,
            *ropes,
        )
        return output, lse

    # The shared-KV forward puts only the batch on grid Y, and so does its backward for bare
    # inputs without a window at latent width != 512 (dQ, atomic and CSR sparse-KV kernels).
    # Windows, RoPE and width 512 backward launch per-head kernels with batch * heads there.
    # The check mirrors the forward launcher: zero-width RoPE counts as absent, and a forward
    # takes the shared schedule for stride-zero KV even without share_kv.
    grid_y_unit = heads
    if triton_work and (share_kv or not requires_grad) and batch * heads > grid_yz_limit:
        from unsloth_zoo._vendored.attn_gym.sparse.gather_attn.impl.triton.primitives import (
            can_use_shared_kv_schedule,
        )

        no_rope = query_rope is None or query_rope.shape[-1] == 0
        ropes = (None, None, None) if no_rope else (query_rope, sparse_rope, local_rope)
        bare_backward = share_kv and not sliding_window_size and no_rope and query.shape[-1] != 512
        if (not requires_grad or bare_backward) and can_use_shared_kv_schedule(
            query, sparse_kv, local_kv, sliding_window_size, *ropes
        ):
            grid_y_unit = 1
    if not triton_work or batch * grid_y_unit <= grid_yz_limit:
        return run(batched, shared)

    # Split every batched operand once, so backward concatenates the slab gradients. The sink
    # is shared by all slabs: its slab gradients accumulate in FP32 before the caller's cast.
    max_batch = grid_yz_limit // grid_y_unit
    sink, cu_q, cu_k = shared
    shared = (None if sink is None else sink.float(), cu_q, cu_k)
    slabs = zip(*(repeat(None) if x is None else x.split(max_batch) for x in batched))
    outputs, lses = zip(*(run(slab, shared) for slab in slabs))
    return torch.cat(outputs), torch.cat(lses)
