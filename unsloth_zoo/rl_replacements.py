# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

__all__ = [
    "RL_REPLACEMENTS"
]

import torch
import inspect
import os
import sys
import math
import logging
from typing import Union, Callable, Optional, List, Dict
from .device_type import DEVICE_TYPE, device_synchronize
from unsloth_zoo.temporary_patches.common import (
    torch_compile_options,
    _maybe_compile,
)
from unsloth_zoo.log import logger



RL_REPLACEMENTS = dict()

# https://github.com/huggingface/trl/blob/main/trl/trainer/utils.py#L1674
@_maybe_compile(dynamic = True, fullgraph = True, options = torch_compile_options,)
def selective_log_softmax(logits, index):
    logits = logits.to(torch.float32)
    # x_i - logsumexp(x) rounds to 0 for a confident token and drops its gradient (arXiv 2610.31642).
    is_target = torch.arange(logits.shape[-1], device = logits.device) == index.unsqueeze(-1)
    selected_logits = torch.where(is_target, logits, 0.0).sum(-1)
    others = torch.where(is_target, torch.finfo(logits.dtype).min, logits)
    per_token_logps = -torch.nn.functional.softplus(torch.logsumexp(others, dim = -1) - selected_logits)
    return per_token_logps
pass

def _truncated_support_mask_impl(
    logits: torch.Tensor, top_k: int, top_p: float, min_p: float, triton_sampler: bool = False,
) -> torch.Tensor:
    if min_p > 0.0:
        probs = torch.softmax(logits, dim = -1)
        logits = logits.masked_fill(probs < min_p * probs.amax(dim = -1, keepdim = True), float("-inf"))
    if triton_sampler:
        # vLLM's Triton top-k / top-p kernels (>= 0.17) keep the whole row when all its logits are equal.
        finite = torch.isfinite(logits)
        row_min = logits.masked_fill(~finite, float("inf")).amin(dim = -1, keepdim = True)
        uniform = logits.amax(dim = -1, keepdim = True) == row_min
        uniform = uniform & finite.any(dim = -1, keepdim = True)
    if top_k > 0 and top_k < logits.shape[-1]:
        if triton_sampler:
            # vLLM's Triton kernel (>= 0.24) keeps at most top_k tokens, ties in vocabulary order; fewer at the row minimum.
            values = torch.topk(logits, top_k, dim = -1).values
            kth = values[:, -1:]
            slots = (values == kth).sum(dim = -1, keepdim = True, dtype = torch.int32)
            more_than_k = finite.sum(dim = -1, keepdim = True, dtype = torch.int32) > top_k
            slots = slots.masked_fill(more_than_k & (kth == row_min), 0)
            tied = logits == kth
            rank = tied.to(torch.int32).cumsum_(dim = -1)
            # NaNs sort first, so a NaN cutoff leaves no finite tokens.
            tied.logical_and_(rank > slots)
            del rank
            dropped = (logits < kth) | kth.isnan() | tied
            del values, kth, tied
            if top_p == 1.0:
                return finite.masked_fill_(dropped & ~uniform, False)
            logits = logits.masked_fill(dropped & ~uniform, float("-inf"))
            del dropped
        else:
            kth = torch.topk(logits, top_k, dim = -1).values[:, -1:]
            if top_p == 1.0:
                return torch.isfinite(logits).masked_fill_(logits < kth, False)
            logits = logits.masked_fill(logits < kth, float("-inf"))
    if triton_sampler:
        del finite, row_min
    if top_p < 1.0:
        # Per sorted position, as vLLM does: a cutoff inside a run of equal logits keeps only part of it.
        sorted_logits, sorted_idx = torch.sort(logits, dim = -1)
        # vLLM computes 1 - top_p in float32; the Python double can round differently and move the cutoff.
        threshold = 1.0 - torch.full((), top_p, dtype = torch.float32, device = logits.device)
        dropped = torch.cumsum(torch.softmax(sorted_logits.float(), dim = -1), dim = -1) <= threshold
        dropped[:, -1] = False
        if triton_sampler:
            dropped = dropped & ~uniform
        logits = logits.scatter(-1, sorted_idx, sorted_logits.masked_fill(dropped, float("-inf")))
    return torch.isfinite(logits)
pass

# Opaque to Inductor: dynamic chunk rows make lowering these reductions raise CantSplit (torch 2.13).
try:
    _truncated_support_mask = torch.library.custom_op(
        "unsloth_zoo::truncated_support_mask", mutates_args = (),
    )(_truncated_support_mask_impl)
    _truncated_support_mask.register_fake(
        lambda logits, top_k, top_p, min_p, triton_sampler = False: torch.empty_like(logits, dtype = torch.bool)
    )
except Exception:
    _truncated_support_mask = _truncated_support_mask_impl
pass

# Mirrors vLLM v1 processed_logprobs; the scored token is always kept so boundary mismatches stay finite.
def _truncated_support_keep(chunk_logits, chunk_index, top_k, top_p, min_p, triton_sampler = False, excluded_ids = None):
    # Kept set shared with the recompute scorer so the two cannot drift.
    index = chunk_index.unsqueeze(-1)
    detached = chunk_logits.detach()
    selected_logits = torch.gather(detached, dim = -1, index = index)
    if excluded_ids is not None:
        # Rows the engine biases to -inf before sampling (suppress_vllm_padded_vocab).
        detached = detached.index_fill(-1, excluded_ids.to(detached.device), float("-inf"))
    keep = _truncated_support_mask(detached, top_k, top_p, min_p, triton_sampler)
    selected_kept = torch.gather(keep, dim = -1, index = index)
    # A tied scored token that the sort dropped replaces one kept token of equal logit.
    smallest_kept, boundary = detached.masked_fill(~keep, float("inf")).min(dim = -1, keepdim = True)
    tied = (~selected_kept) & (selected_logits == smallest_kept)
    keep = keep.scatter(-1, boundary, torch.gather(keep, dim = -1, index = boundary) & ~tied)
    return keep.scatter(-1, index, torch.ones_like(selected_kept))
pass

def _truncated_support_logps(chunk_logits, chunk_index, top_k, top_p, min_p, triton_sampler = False, excluded_ids = None):
    index = chunk_index.unsqueeze(-1)
    selected_logits = torch.gather(chunk_logits, dim = -1, index = index)
    keep = _truncated_support_keep(chunk_logits, chunk_index, top_k, top_p, min_p, triton_sampler, excluded_ids)
    # Target excluded from the normaliser; finfo.min, not -inf, keeps a lone kept target finite.
    others = (chunk_logits - selected_logits).masked_fill(~keep, float("-inf"))
    others = others.scatter(-1, index, torch.full_like(selected_logits, torch.finfo(others.dtype).min))
    return -torch.nn.functional.softplus(torch.logsumexp(others, dim = -1))
pass

class _RawLogitsMargin(torch.autograd.Function):
    """logsumexp(non-target logits) - target logit, without saving fp32 vocab tiles.

    Eager autograd retains the masked logits and target masks from *every* chunk.
    Keep the input and one normalizer per row instead. Leave softplus outside the
    function so even confident tokens get the same small gradient as before.
    """

    @staticmethod
    def forward(ctx, logits, index, temperature, step):
        rows, vocab = logits.shape
        columns = torch.arange(vocab, device = logits.device)
        lse = logits.new_empty(rows, dtype = torch.float32)
        margin = torch.empty_like(lse)
        for lo in range(0, rows, step):
            tile = slice(lo, lo + step)
            # Always private, including when the model returns fp32 logits.
            z = logits[tile].to(torch.float32, copy = True)
            if temperature != 1.0:
                z.div_(temperature)
            target = columns == index[tile, None]
            selected = torch.where(target, z, 0.0).sum(-1)
            z.masked_fill_(target, torch.finfo(z.dtype).min)
            lse[tile] = torch.logsumexp(z, dim = -1)
            margin[tile] = lse[tile] - selected
            del z, target
        # Keep only the completion IDs, which may be a view or an inference tensor.
        ctx.save_for_backward(logits, index.clone(), lse)
        ctx.temperature = temperature
        ctx.step = step
        return margin

    @staticmethod
    def backward(ctx, grad_margin):
        logits, index, lse = ctx.saved_tensors
        columns = torch.arange(logits.shape[1], device = logits.device)
        grad = torch.empty_like(logits)
        for lo in range(0, logits.shape[0], ctx.step):
            tile = slice(lo, lo + ctx.step)
            target = columns == index[tile, None]
            # d margin / dz is -1 at the target and softmax over the other columns.
            if torch.is_grad_enabled():
                # create_graph needs the dependence of the normalizer on the input.
                z = logits[tile].float() / ctx.temperature
                others = z.masked_fill(target, torch.finfo(z.dtype).min)
                prob = (others - torch.logsumexp(others, dim = -1, keepdim = True)).exp()
                grad[tile] = prob.masked_fill(target, -1.0) * grad_margin[tile, None] / ctx.temperature
            else:
                z = logits[tile].to(torch.float32, copy = True)
                if ctx.temperature != 1.0:
                    z.div_(ctx.temperature)
                # The target can be arbitrarily far above the non-target normalizer.
                z.sub_(lse[tile, None]).masked_fill_(target, 0.0).exp_()
                z.masked_fill_(target, -1.0)
                z.mul_(grad_margin[tile, None])
                if ctx.temperature != 1.0:
                    z.div_(ctx.temperature)
                grad[tile] = z
            del z, target
        return grad, None, None, None


def _raw_logits_logps(logits, index, temperature, chunks):
    rows, vocab = logits.shape
    # A single completion can be a contiguous view of the entire prompt + completion.
    # Don't pin that larger allocation until backward. Clone outside the custom op so
    # higher-order gradients still flow to the original view.
    if logits.untyped_storage().nbytes() > logits.numel() * logits.element_size():
        logits = logits.clone()
    # Apply the same 64M-element tile ceiling as raw-logits entropy, even for chunks=1.
    step = max(1, min((rows + chunks - 1) // chunks, (1 << 26) // vocab))
    cap = _grpo_max_rows_per_chunk()
    if cap > 0:
        step = min(step, cap)
    margin = _RawLogitsMargin.apply(logits, index, temperature, step)
    return -torch.nn.functional.softplus(margin)


@_maybe_compile(dynamic = True, fullgraph = True, options = torch_compile_options,)
def chunked_selective_log_softmax(
    logits,
    index,
    temperature: float = 1.0,
    chunks: int = 4,
    support_top_k: int = 0,
    support_top_p: float = 1.0,
    support_min_p: float = 0.0,
    support_triton_sampler: bool = False,
    support_excluded_ids: Optional[torch.Tensor] = None,
):
    # Fixed `chunks` row ranges; see chunked_hidden_states_selective_log_softmax.
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_index = index.reshape(-1)
    # Fewer rows than chunks: one row per range, never empty ranges.
    chunks = max(1, min(chunks, flat_logits.shape[0]))
    # Inductor already rematerializes the masks. Only eager full-vocabulary training
    # needs a bounded backward; leave sampling support and tensor temperatures alone.
    if (
        not torch.compiler.is_compiling() and torch.is_grad_enabled() and logits.requires_grad
        and support_top_k <= 0 and support_top_p >= 1.0 and support_min_p <= 0.0
        and support_excluded_ids is None and not torch.is_tensor(temperature)
        and type(flat_logits) is torch.Tensor and flat_logits.shape[1] > 0
        and not torch._C._are_functorch_transforms_active()
        and torch.autograd.forward_ad.unpack_dual(flat_logits).tangent is None
    ):
        # This function's source is also copied into generated trainers.
        from unsloth_zoo.rl_replacements import _raw_logits_logps
        return _raw_logits_logps(flat_logits, flat_index, temperature, chunks).reshape(logits.shape[:2])
    bounds = [(i * flat_logits.shape[0]) // chunks for i in range(chunks + 1)]
    chunked_logits = [flat_logits[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    chunked_index  = [flat_index[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    all_per_token_logps = []
    for chunk_logits, chunk_index in zip(chunked_logits, chunked_index):
        chunk_logits = chunk_logits.to(torch.float32)
        if temperature != 1.0:
            chunk_logits = chunk_logits / temperature
        if support_top_k > 0 or support_top_p < 1.0 or support_min_p > 0.0 or support_excluded_ids is not None:
            all_per_token_logps.append(_truncated_support_logps(
                chunk_logits, chunk_index, support_top_k, support_top_p, support_min_p,
                support_triton_sampler, support_excluded_ids,
            ))
            continue
        # Target excluded from the normaliser: x_i - logsumexp(x) drops the gradient of confident tokens.
        is_target = torch.arange(chunk_logits.shape[-1], device = chunk_logits.device) == chunk_index.unsqueeze(-1)
        selected_logits = torch.where(is_target, chunk_logits, 0.0).sum(-1)
        others = torch.where(is_target, torch.finfo(chunk_logits.dtype).min, chunk_logits)
        per_token_logps = -torch.nn.functional.softplus(torch.logsumexp(others, dim = -1) - selected_logits)
        all_per_token_logps.append(per_token_logps)
    pass
    all_per_token_logps = torch.concat(all_per_token_logps)
    all_per_token_logps = all_per_token_logps.reshape((logits.shape[0], logits.shape[1]))
    return all_per_token_logps
pass

RL_REPLACEMENTS["selective_log_softmax"] = chunked_selective_log_softmax

@_maybe_compile(dynamic = True, fullgraph = True, options = torch_compile_options,)
def chunked_hidden_states_selective_log_softmax(
    hidden_states: torch.Tensor,
    lm_head: torch.Tensor,
    index: torch.Tensor,
    chunks: int = 4,
    logit_scale_multiply: float = 0.0,
    logit_scale_divide: float = 0.0,
    logit_softcapping: float = 0.0,
    temperature: float = 1.0,
    # Read the env in the default, not the body: Dynamo cannot trace os.environ on torch 2.4.
    max_rows_per_chunk: int = (
        int(os.environ.get("UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK", "0").strip())
        if os.environ.get("UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK", "0").strip().isdigit()
        else 0
    ),
    lm_head_bias: Optional[torch.Tensor] = None,
    support_top_k: int = 0,
    support_top_p: float = 1.0,
    support_min_p: float = 0.0,
    support_triton_sampler: bool = False,
    support_excluded_ids: Optional[torch.Tensor] = None,
    # Env read in the default for Dynamo; pairs with the head_dtype=float32 that load_vllm requests.
    fp32_lm_head: bool = (
        os.environ.get("UNSLOTH_VLLM_FP32_LM_HEAD", "0").strip().lower() in ("1", "true", "on", "yes")
    ),
    # When the flag is unset, a non-ROCm CUDA head may use fp32 to match vLLM's default fp32 rollout head.
    fp32_lm_head_cuda: bool = (
        os.environ.get("UNSLOTH_VLLM_FP32_LM_HEAD", "").strip() == ""
        # Inline import: this source is also copied into the compiled trainer.
        and not __import__("unsloth_zoo.rocm_build", fromlist = ["is_rocm_torch"]).is_rocm_torch(torch)
        and torch.cuda.is_available()
        and os.environ.get("UNSLOTH_LOGPROB_FP32_LOGITS", "1") == "1"
        and hasattr(torch.ops.aten.mm, "dtype")
    ),
    # Older Unsloth scores old / ref here and the policy with the fused kernel: one scorer keeps ratio at 1.
    fused_linear: bool = (
        os.environ.get("UNSLOTH_FUSED_LINEAR", "1") != "0"
        and os.environ.get("UNSLOTH_GRPO_CHUNKED_LOGPROBS", "1") != "0"
    ),
) -> torch.Tensor:
    # All Unsloth Zoo code licensed under AGPL3
    from unsloth_zoo.fused_losses import chunked_logprob as _chunked_logprob
    fp32_lm_head = fp32_lm_head or (fp32_lm_head_cuda and _chunked_logprob.fp32_lm_head_auto_ok(lm_head))
    # The fused kernel's logits are already float32-out where fused_fp32_logits_ok holds.
    if (fused_linear and _chunked_logprob._FUSED_LINEAR
            and (not fp32_lm_head or _chunked_logprob.fused_fp32_logits_ok(lm_head))
            and support_top_k == 0 and support_top_p == 1.0 and support_min_p == 0.0
            and support_excluded_ids is None):
        return _chunked_logprob.unsloth_chunked_logprobs(
            hidden_states, lm_head, index,
            temperature = temperature,
            logit_scale_multiply = logit_scale_multiply,
            logit_scale_divide = logit_scale_divide,
            logit_softcapping = logit_softcapping,
            lm_head_bias = lm_head_bias,
            max_rows_per_chunk = max_rows_per_chunk if max_rows_per_chunk > 0 else None,
        ).reshape((hidden_states.shape[0], hidden_states.shape[1]))
    # No torch._check for width: it reports only "Expected cond to be True"; the matmul prints both operands.
    flat_hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_index = index.reshape(-1)

    # Caps the rows x vocab logits held per chunk; the concatenated result is unchanged.
    if max_rows_per_chunk > 0:
        n_rows = flat_hidden_states.shape[0]
        chunks = max(chunks, -(-n_rows // max_rows_per_chunk))
        chunks = min(chunks, max(n_rows, 1))

    # One-row chunks with a trainable head can crash or give NaN head gradients in Inductor (torch 2.13).
    lm_head_grad = torch.is_grad_enabled() and lm_head.requires_grad
    if lm_head_grad and flat_hidden_states.shape[0] < 2 * chunks:
        chunks = max(flat_hidden_states.shape[0] // 2, 1)

    n_rows = flat_hidden_states.shape[0]
    chunks = max(1, min(chunks, n_rows))
    bounds = [(i * n_rows) // chunks for i in range(chunks + 1)]
    chunked_hidden_states = [flat_hidden_states[a:b] for a, b in zip(bounds[:-1], bounds[1:])]
    chunked_index = [flat_index[a:b] for a, b in zip(bounds[:-1], bounds[1:])]

    # A 16-bit CUDA head projects to float32 without a copy; else cast once so all chunks share one fp32 head.
    fp32_out = fp32_lm_head and _chunked_logprob.fp32_out_linear_ok(lm_head)
    if fp32_lm_head and not fp32_out:
        lm_head = lm_head.to(torch.float32)
        if lm_head_bias is not None:
            lm_head_bias = lm_head_bias.to(torch.float32)

    all_per_token_logps = []

    for chunk_hidden_states, chunk_index in zip(chunked_hidden_states, chunked_index):
        # accelerate can place the output head on a different device from the hidden states.
        chunk_hidden_states = chunk_hidden_states.to(device = lm_head.device, dtype = lm_head.dtype)
        chunk_index = chunk_index.to(lm_head.device)
        if fp32_out:
            with torch.autocast(device_type = chunk_hidden_states.device.type, enabled = False):
                chunk_logits = _chunked_logprob.fp32_out_linear(chunk_hidden_states, lm_head, lm_head_bias)
        elif fp32_lm_head:
            # The GRPO loss runs this under bf16 / fp16 autocast, which would downcast the matmul.
            with torch.autocast(device_type = chunk_hidden_states.device.type, enabled = False):
                chunk_logits = torch.nn.functional.linear(chunk_hidden_states, lm_head, lm_head_bias)
        elif lm_head_bias is None:
            chunk_logits = chunk_hidden_states @ lm_head.t()
        else:
            chunk_logits = torch.nn.functional.linear(chunk_hidden_states, lm_head, lm_head_bias)

        if logit_scale_multiply != 0.0:
            chunk_logits = chunk_logits * logit_scale_multiply
        if logit_scale_divide != 0.0:
            chunk_logits = chunk_logits / logit_scale_divide
        if logit_softcapping != 0.0:
            chunk_logits = logit_softcapping * torch.tanh(chunk_logits / logit_softcapping)

        chunk_logits = chunk_logits.to(torch.float32)

        if temperature != 1.0:
            chunk_logits = chunk_logits / temperature

        if support_top_k > 0 or support_top_p < 1.0 or support_min_p > 0.0 or support_excluded_ids is not None:
            per_token_logps = _truncated_support_logps(
                chunk_logits, chunk_index, support_top_k, support_top_p, support_min_p,
                support_triton_sampler, support_excluded_ids,
            )
        else:
            # Target excluded from the normaliser: x_i - logsumexp(x) drops the gradient of confident tokens.
            is_target = torch.arange(chunk_logits.shape[-1], device = chunk_logits.device) == chunk_index.unsqueeze(-1)
            selected_logits = torch.where(is_target, chunk_logits, 0.0).sum(-1)
            others = torch.where(is_target, torch.finfo(chunk_logits.dtype).min, chunk_logits)
            per_token_logps = -torch.nn.functional.softplus(torch.logsumexp(others, dim = -1) - selected_logits)
        all_per_token_logps.append(per_token_logps.to(hidden_states.device))

    all_per_token_logps = torch.concat(all_per_token_logps)

    all_per_token_logps = all_per_token_logps.reshape((hidden_states.shape[0], hidden_states.shape[1]))
    return all_per_token_logps

RL_REPLACEMENTS["grpo_selective_log_softmax"] = chunked_hidden_states_selective_log_softmax

# Recomputes each chunk's logits in backward; its source is copied into trainers, so keep it self-contained.
def chunked_hidden_states_selective_log_softmax_recompute(
    hidden_states: torch.Tensor,
    lm_head: torch.Tensor,
    index: torch.Tensor,
    chunks: int = 4,
    logit_scale_multiply: float = 0.0,
    logit_scale_divide: float = 0.0,
    logit_softcapping: float = 0.0,
    temperature: float = 1.0,
    max_rows_per_chunk: int = (
        int(os.environ.get("UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK", "0").strip())
        if os.environ.get("UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK", "0").strip().isdigit()
        else 0
    ),
    lm_head_bias: Optional[torch.Tensor] = None,
    return_entropy: bool = False,
    # Must match chunked_hidden_states_selective_log_softmax, which scores old / ref logps.
    fp32_lm_head: bool = (
        os.environ.get("UNSLOTH_VLLM_FP32_LM_HEAD", "0").strip().lower() in ("1", "true", "on", "yes")
    ),
    # When the flag is unset, a non-ROCm CUDA head may use fp32 to match vLLM's default fp32 rollout head.
    fp32_lm_head_cuda: bool = (
        os.environ.get("UNSLOTH_VLLM_FP32_LM_HEAD", "").strip() == ""
        # Inline import: this source is also copied into the compiled trainer.
        and not __import__("unsloth_zoo.rocm_build", fromlist = ["is_rocm_torch"]).is_rocm_torch(torch)
        and torch.cuda.is_available()
        and os.environ.get("UNSLOTH_LOGPROB_FP32_LOGITS", "1") == "1"
        and hasattr(torch.ops.aten.mm, "dtype")
    ),
    fused_linear: bool = (
        os.environ.get("UNSLOTH_FUSED_LINEAR", "1") != "0"
        and os.environ.get("UNSLOTH_GRPO_CHUNKED_LOGPROBS", "1") != "0"
    ),
    # False when entropies only feed a mask or a metric: a frozen head then keeps the no-recompute backward.
    entropy_requires_grad: bool = True,
):
    # All Unsloth Zoo code licensed under AGPL3
    # Body-local: this source is copied into the generated trainer without its imports.
    from unsloth_zoo.fused_losses import chunked_logprob as _chunked_logprob
    from unsloth_zoo.out_of_memory import is_out_of_memory, out_of_memory_errors
    fp32_lm_head = fp32_lm_head or (fp32_lm_head_cuda and _chunked_logprob.fp32_lm_head_auto_ok(lm_head))
    # hidden_states None is the import-time build call below: it only sets up the recompute function.
    if (hidden_states is not None and fused_linear and _chunked_logprob._FUSED_LINEAR
            and (not fp32_lm_head or _chunked_logprob.fused_fp32_logits_ok(lm_head))):
        from unsloth_zoo.fused_losses.fused_linear import fused_linear_logprobs
        return fused_linear_logprobs(
            hidden_states, lm_head, index, bias = lm_head_bias, temperature = temperature,
            logit_scale_multiply = logit_scale_multiply, logit_scale_divide = logit_scale_divide,
            logit_softcapping = logit_softcapping, return_entropy = return_entropy,
            entropy_requires_grad = entropy_requires_grad,
            max_rows_per_chunk = max_rows_per_chunk if max_rows_per_chunk > 0 else None,
        )
    self_fn = chunked_hidden_states_selective_log_softmax_recompute
    function = getattr(self_fn, "_autograd_function", None)
    if function is None:
        def post_forward(logits, index, scale_multiply, scale_divide, softcapping, temperature, with_entropy):
            # The scale / softcap run in the matmul dtype, then float32, exactly as the plain path.
            if scale_multiply != 0.0:
                logits = logits * scale_multiply
            if scale_divide != 0.0:
                logits = logits / scale_divide
            if softcapping != 0.0:
                logits = softcapping * torch.tanh(logits / softcapping)
            logits = logits.to(torch.float32)
            if temperature != 1.0:
                logits = logits / temperature
            # Target excluded from the normaliser; logaddexp because selected - logp cancels when the target trails.
            is_target = torch.arange(logits.shape[-1], device = logits.device) == index.unsqueeze(-1)
            selected = torch.where(is_target, logits, 0.0).sum(-1)
            lse_others = torch.logsumexp(torch.where(is_target, torch.finfo(logits.dtype).min, logits), dim = -1)
            logp = -torch.nn.functional.softplus(lse_others - selected)
            logsumexp = torch.logaddexp(lse_others, selected)
            if with_entropy:
                # logsumexp - sum(p * z) cancels badly; the clamp makes a -inf logit contribute 0, not NaN.
                log_p = (logits - logsumexp.unsqueeze(-1)).clamp(min = torch.finfo(torch.float32).min)
                entropy = -(torch.exp(log_p) * log_p).sum(-1)
            else:
                entropy = torch.zeros_like(logsumexp)
            return logp, logsumexp, entropy

        def post_backward(
            logits, index, logsumexp, logp, entropy, grad_logps, grad_entropy,
            scale_multiply, scale_divide, softcapping, temperature, with_entropy,
        ):
            # Rebuild z exactly as the forward did, so p matches the saved logsumexp.
            z = logits
            if scale_multiply != 0.0:
                z = z * scale_multiply
            if scale_divide != 0.0:
                z = z / scale_divide
            if softcapping != 0.0:
                z = softcapping * torch.tanh(z / softcapping)
                x = logits.to(torch.promote_types(logits.dtype, torch.float32))
                if scale_multiply != 0.0:
                    x = x * scale_multiply
                if scale_divide != 0.0:
                    x = x / scale_divide
                tanh = torch.tanh(x / softcapping)
            z = z.to(torch.float32)
            if temperature != 1.0:
                z = z / temperature
            log_p = (z - logsumexp.unsqueeze(-1)).clamp(min = torch.finfo(torch.float32).min)
            p = torch.exp(log_p)
            # d logp / dz = onehot - p, with 1 - p_t = -expm1(logp) for the target; d H / dz = -p * (log p + H).
            onehot = torch.arange(z.shape[-1], device = z.device) == index.unsqueeze(-1)
            grad_z = torch.where(onehot, -torch.expm1(logp).unsqueeze(-1), -p) * grad_logps.unsqueeze(-1)
            if with_entropy:
                grad_z = grad_z - p * grad_entropy.unsqueeze(-1) * (log_p + entropy.unsqueeze(-1))
            if temperature != 1.0:
                grad_z = grad_z / temperature
            if softcapping != 0.0:
                grad_z = grad_z * (1.0 - tanh * tanh)
            if scale_divide != 0.0:
                grad_z = grad_z / scale_divide
            if scale_multiply != 0.0:
                grad_z = grad_z * scale_multiply
            return grad_z.to(logits.dtype)

        try:
            from unsloth_zoo.temporary_patches.common import _maybe_compile as compile_function
        except ImportError:
            compile_function = torch.compile
        compiled_forward  = compile_function(dynamic = True, fullgraph = True)(post_forward)
        compiled_backward = compile_function(dynamic = True, fullgraph = True)(post_backward)

        def run(kernel, eager, *args):
            # The cached autograd function can outlive the _use_compiled flag.
            if getattr(self_fn, "_use_compiled", True):
                try:
                    return kernel(*args)
                except Exception as error:
                    # Checkpoint control flow is not a compile failure: re-raise it and keep the compiled path on.
                    if type(error).__name__ in ("_StopRecomputationError", "CheckpointError"):
                        raise
                    # An OOM is transient: run eager for this call only.
                    if not (
                        is_out_of_memory(error)
                        or is_out_of_memory(getattr(error, "inner_exception", None))
                    ):
                        self_fn._use_compiled = False
            return eager(*args)

        # aten::mm.dtype (torch >= 2.8) has CUDA / ROCm kernels only.
        mm_out_dtype = {"cuda": hasattr(torch.ops.aten.mm, "dtype")}

        def mm_float32(a, b):
            # fp16 GEMM with float32 output where it exists, else a float32 matmul of the chunk.
            if mm_out_dtype.get(a.device.type, False):
                try:
                    return torch.mm(a, b, out_dtype = torch.float32)
                except out_of_memory_errors():
                    raise
                except (TypeError, RuntimeError, NotImplementedError):
                    mm_out_dtype[a.device.type] = False
            return torch.mm(a.float(), b.float())

        def chunk_logits(chunk_hidden_states, lm_head, lm_head_bias):
            chunk_hidden_states = chunk_hidden_states.to(device = lm_head.device, dtype = lm_head.dtype)
            if lm_head_bias is None:
                return chunk_hidden_states @ lm_head.t()
            return torch.nn.functional.linear(chunk_hidden_states, lm_head, lm_head_bias)

        class ChunkedSelectiveLogSoftmax(torch.autograd.Function):
            @staticmethod
            def forward(ctx, hidden_states, lm_head, lm_head_bias, index, bounds, transforms):
                device_type = lm_head.device.type
                ctx.autocast_kwargs = dict(
                    device_type = device_type,
                    enabled = torch.is_autocast_enabled(device_type),
                    dtype = torch.get_autocast_dtype(device_type),
                    cache_enabled = torch.is_autocast_cache_enabled(),
                )
                logps, logsumexps, entropies = [], [], []
                for a, b in zip(bounds[:-1], bounds[1:]):
                    logits = chunk_logits(hidden_states[a:b], lm_head, lm_head_bias)
                    chunk_index = index[a:b].to(lm_head.device)
                    logp, logsumexp, entropy = run(
                        compiled_forward, post_forward, logits, chunk_index, *transforms,
                    )
                    logps.append(logp)
                    logsumexps.append(logsumexp)
                    entropies.append(entropy)
                logps = torch.cat(logps).to(hidden_states.device)
                entropies = torch.cat(entropies).to(hidden_states.device)
                ctx.save_for_backward(hidden_states, lm_head, lm_head_bias, index, torch.cat(logsumexps), logps, entropies)
                ctx.bounds = bounds
                ctx.transforms = transforms
                return logps, entropies

            @staticmethod
            def backward(ctx, grad_logps, grad_entropies):
                hidden_states, lm_head, lm_head_bias, index, logsumexps, logps, entropies = ctx.saved_tensors
                from unsloth_zoo.rocm_gemm_ktail import token_parts
                need_hidden, need_head, need_bias = ctx.needs_input_grad[:3]
                device = lm_head.device
                if grad_logps is None:
                    grad_logps = torch.zeros_like(entropies)
                if grad_entropies is None:
                    grad_entropies = torch.zeros_like(entropies)
                grad_logps = grad_logps.to(device = device, dtype = torch.float32)
                grad_entropies = grad_entropies.to(device = device, dtype = torch.float32)
                entropies = entropies.to(device)
                grad_hidden = torch.empty_like(hidden_states) if need_hidden else None
                grad_head = None
                grad_bias = torch.zeros(lm_head_bias.shape, dtype = torch.float32, device = device) if need_bias else None
                head = None
                for a, b in zip(ctx.bounds[:-1], ctx.bounds[1:]):
                    chunk_hidden_states = hidden_states[a:b]
                    with torch.no_grad(), torch.autocast(**ctx.autocast_kwargs):
                        logits = chunk_logits(chunk_hidden_states, lm_head, lm_head_bias)
                    grad_logits = run(
                        compiled_backward, post_backward,
                        logits, index[a:b].to(device), logsumexps[a:b], logps[a:b].to(device), entropies[a:b],
                        grad_logps[a:b], grad_entropies[a:b], *ctx.transforms,
                    )
                    del logits
                    if head is None:
                        head = lm_head if lm_head.dtype == grad_logits.dtype else lm_head.to(grad_logits.dtype)
                        half_to_float32 = grad_logits.dtype == torch.float16
                    if need_hidden:
                        if half_to_float32 and hidden_states.dtype != torch.float16:
                            # A bf16 / fp32 hidden state can hold a row sum an fp16 product cannot.
                            grad_chunk = mm_float32(grad_logits, head)
                        else:
                            grad_chunk = grad_logits @ head
                        grad_hidden[a:b] = grad_chunk.to(device = hidden_states.device, dtype = hidden_states.dtype)
                        del grad_chunk
                    if need_head:
                        x = chunk_hidden_states.to(device = device, dtype = grad_logits.dtype)
                        if grad_head is None:
                            # fp16 chunk products and running sums can overflow before they cancel, so accumulate them in float32.
                            same_dtype = lm_head.dtype == grad_logits.dtype and not half_to_float32
                            grad_head = torch.zeros(
                                lm_head.shape, device = device,
                                dtype = grad_logits.dtype if same_dtype else torch.float32,
                            )
                        if grad_head.dtype == grad_logits.dtype:
                            for g_t, x_part in token_parts(grad_logits.t(), x):
                                grad_head.addmm_(g_t, x_part)
                                del g_t, x_part
                        elif half_to_float32:
                            grad_head.add_(mm_float32(grad_logits.t(), x))
                        else:
                            for g_t, x_part in token_parts(grad_logits.t(), x):
                                grad_head.add_(g_t @ x_part)
                                del g_t, x_part
                    if need_bias:
                        grad_bias.add_(grad_logits.to(torch.float32).sum(0))
                    del grad_logits
                if need_head:
                    grad_head = grad_head.to(lm_head.dtype)
                if need_bias:
                    grad_bias = grad_bias.to(lm_head_bias.dtype)
                return grad_hidden, grad_head, grad_bias, None, None, None

        self_fn._use_compiled = getattr(self_fn, "_use_compiled", True)
        self_fn._autograd_function = function = ChunkedSelectiveLogSoftmax

    if hidden_states is None:
        # Build-only import call: an outer torch.compile(fullgraph = True) cannot trace the setup above.
        return function
    flat_hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_index = index.reshape(-1)
    n_rows = flat_hidden_states.shape[0]
    if max_rows_per_chunk > 0:
        chunks = max(chunks, -(-n_rows // max_rows_per_chunk))
        chunks = min(chunks, max(n_rows, 1))
    if torch.is_grad_enabled() and lm_head.requires_grad and n_rows < 2 * chunks:
        chunks = max(n_rows // 2, 1)
    chunks = max(1, min(chunks, n_rows))
    bounds = tuple((i * n_rows) // chunks for i in range(chunks + 1))
    transforms = (
        float(logit_scale_multiply), float(logit_scale_divide),
        float(logit_softcapping), float(temperature), bool(return_entropy),
    )
    if fp32_lm_head:
        # Autocast would downcast the matmul; forward saves the disabled state, so backward recomputes in fp32 too.
        lm_head = lm_head.to(torch.float32)
        if lm_head_bias is not None:
            lm_head_bias = lm_head_bias.to(torch.float32)
        with torch.autocast(device_type = lm_head.device.type, enabled = False):
            logps, entropies = function.apply(flat_hidden_states, lm_head, lm_head_bias, flat_index, bounds, transforms)
    else:
        logps, entropies = function.apply(flat_hidden_states, lm_head, lm_head_bias, flat_index, bounds, transforms)
    logps = logps.reshape(hidden_states.shape[0], hidden_states.shape[1])
    if return_entropy:
        return logps, entropies.reshape(hidden_states.shape[0], hidden_states.shape[1])
    return logps
pass
chunked_hidden_states_selective_log_softmax_recompute(None, None, None)
RL_REPLACEMENTS["grpo_selective_log_softmax_recompute"] = chunked_hidden_states_selective_log_softmax_recompute


def grpo_fp32_lm_head_default(lm_head = None):
    """Must match the scorers' fp32_lm_head defaults; reads UNSLOTH_VLLM_FP32_LM_HEAD at call time."""
    value = os.environ.get("UNSLOTH_VLLM_FP32_LM_HEAD", "").strip()
    if value.lower() in ("1", "true", "on", "yes"):
        return True
    from unsloth_zoo.fused_losses import chunked_logprob as _chunked_logprob
    from unsloth_zoo.rocm_build import is_rocm_torch
    return bool(
        value == "" and not is_rocm_torch(torch) and torch.cuda.is_available()
        and os.environ.get("UNSLOTH_LOGPROB_FP32_LOGITS", "1") == "1"
        and hasattr(torch.ops.aten.mm, "dtype")
        and (lm_head is None or _chunked_logprob.fp32_lm_head_auto_ok(lm_head))
    )


def grpo_scorer_keeps_logits(support_kwargs = None, lm_head = None, **extra_kwargs):
    """True when GRPO falls back to the old chunked scorer, which keeps every chunk's logits for backward."""
    support = dict(support_kwargs or {}, **extra_kwargs)
    fp32_head = support.get("fp32_lm_head", grpo_fp32_lm_head_default(lm_head))
    from unsloth_zoo.fused_losses import chunked_logprob as _chunked_logprob
    fused_fp32 = _chunked_logprob._FUSED_FP32_LOGITS if lm_head is None else _chunked_logprob.fused_fp32_logits_ok(lm_head)
    return bool(
        (not _chunked_logprob._FUSED_LINEAR)
        or (fp32_head and not fused_fp32)
        or support.get("support_top_k", 0)
        or support.get("support_top_p", 1.0) != 1.0
        or support.get("support_min_p", 0.0)
        or support.get("support_excluded_ids") is not None
        or os.environ.get("UNSLOTH_GRPO_CHUNKED_LOGPROBS", "1") == "0"
    )


def grpo_kept_set_requested(support_kwargs = None):
    support = support_kwargs or {}
    return bool(
        support.get("support_top_k", 0)
        or support.get("support_top_p", 1.0) != 1.0
        or support.get("support_min_p", 0.0)
        or support.get("support_excluded_ids") is not None
    )


def _kept_set_rows_per_chunk(vocab_size, max_rows_per_chunk = 0):
    # About 30 bytes of sort / softmax transients per logit, so chunks are capped near 64M logits.
    env = os.environ.get("UNSLOTH_GRPO_KEPT_SET_MAX_LOGITS", "").strip()
    budget = int(env) if env.isdigit() and int(env) > 0 else (1 << 26)
    rows = max(1, budget // max(int(vocab_size), 1))
    if max_rows_per_chunk and max_rows_per_chunk > 0:
        rows = min(rows, int(max_rows_per_chunk))
    return rows


def _pack_bool_rows(mask):
    # 1 bit per logit, little-endian.
    rows, V = mask.shape
    pad = (-V) % 8
    if pad:
        mask = torch.nn.functional.pad(mask, (0, pad))
    weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype = torch.uint8, device = mask.device)
    return (mask.view(rows, -1, 8).to(torch.uint8) * weights).sum(-1, dtype = torch.uint8)


def _unpack_bool_rows(packed, V):
    shifts = torch.arange(8, dtype = torch.uint8, device = packed.device)
    bits = (packed.unsqueeze(-1) >> shifts) & 1
    return bits.view(packed.shape[0], -1)[:, :V].to(torch.bool)


def _kept_set_sparse_max_density():
    """Max kept-id union / vocabulary for the sparse backward on W[kept ids]; 0 is always dense."""
    if os.environ.get("UNSLOTH_GRPO_KEPT_SET_SPARSE", "1").strip().lower() in ("0", "false", "off", "no"):
        return 0.0
    env = os.environ.get("UNSLOTH_GRPO_KEPT_SET_SPARSE_MAX_DENSITY", "").strip()
    try:
        value = float(env) if env else _KEPT_SET_SPARSE_MAX_DENSITY
    except ValueError:
        return _KEPT_SET_SPARSE_MAX_DENSITY
    return min(max(value, 0.0), 1.0) if math.isfinite(value) else _KEPT_SET_SPARSE_MAX_DENSITY


def _kept_set_is_compiling():
    # The CSR size is data-dependent, so torch.compile gets the packed mask and no counters.
    try:
        return torch.compiler.is_compiling()
    except AttributeError:
        return torch._dynamo.is_compiling()


# Above this union / vocab fraction the sparse backward's transients can exceed the dense ones.
_KEPT_SET_SPARSE_MAX_DENSITY = 0.45


def _kept_set_save(keep, sparse, z = None, logits = None, logits_dtype = None):
    # CSR only while smaller than the 1-bit mask; reusing the forward's z keeps p consistent with lse.
    rows, V = keep.shape
    if sparse and z is not None:
        counts = keep.sum(-1, dtype = torch.int32)
        nnz = int(counts.sum())
        per_id = 4 + z.element_size() + (logits.element_size() if logits is not None else 0)
        if nnz * per_id + rows * 4 < rows * ((V + 7) // 8):
            row_ids, col_ids = keep.nonzero(as_tuple = True)
            return (
                "csr", counts, col_ids.to(torch.int32), z[row_ids, col_ids],
                None if logits is None else logits[row_ids, col_ids], logits_dtype,
            )
    # Declined: the caller frees z / logits before packing the mask.
    return None


def _kept_set_logits(chunk_hidden_states, lm_head, lm_head_bias, fp32_out = False):
    chunk_hidden_states = chunk_hidden_states.to(device = lm_head.device, dtype = lm_head.dtype)
    if fp32_out:
        # No grad needed here: _KeptSetLogprobs has its own backward.
        from unsloth_zoo.fused_losses.chunked_logprob import fp32_out_linear
        with torch.no_grad():
            return fp32_out_linear(chunk_hidden_states, lm_head, lm_head_bias)
    if lm_head_bias is None:
        return chunk_hidden_states @ lm_head.t()
    return torch.nn.functional.linear(chunk_hidden_states, lm_head, lm_head_bias)


def _kept_set_transform(logits, scale_multiply, scale_divide, softcapping, temperature):
    # Same op order and dtypes as chunked_hidden_states_selective_log_softmax.
    if scale_multiply != 0.0:
        logits = logits * scale_multiply
    if scale_divide != 0.0:
        logits = logits / scale_divide
    if softcapping != 0.0:
        logits = softcapping * torch.tanh(logits / softcapping)
    logits = logits.to(torch.float32)
    if temperature != 1.0:
        logits = logits / temperature
    return logits


class _SamplingMaskSupport:
    """Scores tokens over TRL's sampling_mask candidate sets [B, T, K], -1 padded; at() / grid() set keep()'s slots."""

    def __init__(self, sampling_mask):
        rows, self.length, width = sampling_mask.shape
        self.ids = sampling_mask.reshape(rows * self.length, width)
        self.rows = torch.arange(rows, device = sampling_mask.device)
        self.starts = torch.zeros_like(self.rows)
        self.slots = None

    def select(self, rows):
        self.rows, self.starts = self.rows[rows.to(self.rows.device)], self.starts[rows.to(self.rows.device)]

    def at(self, rows, cols):
        device = self.ids.device
        rows, cols = torch.broadcast_tensors(torch.as_tensor(rows, device = device), cols.to(device))
        steps = cols - self.starts[rows]
        inside = (cols >= 0) & (steps >= 0) & (steps < self.length)
        self.slots = torch.where(inside, self.rows[rows] * self.length + steps, -1).reshape(-1)

    def grid(self, row, shape):
        device = self.ids.device
        self.at(torch.arange(row, row + shape[0], device = device).unsqueeze(1), torch.arange(shape[1], device = device))

    def keep(self, chunk_index, start, vocab_size):
        # A slot without candidates (prompt, padding) keeps every token.
        slots = self.slots[start : start + chunk_index.shape[0]]
        ids = self.ids[slots.clamp_min(0)].masked_fill(slots.unsqueeze(-1) < 0, -1).to(chunk_index.device)
        inside = (ids >= 0) & (ids < vocab_size)
        keep = torch.zeros((ids.shape[0], vocab_size + 1), dtype = torch.bool, device = ids.device)
        keep = keep.scatter_(1, torch.where(inside, ids, vocab_size), True)[:, :vocab_size]
        keep |= ~inside.any(dim = -1, keepdim = True)
        return keep.scatter_(1, chunk_index.unsqueeze(-1), True)

    def hidden_logps(self, hidden_states, lm_head, index, chunks = 4, *transforms, **kwargs):
        return grpo_chunked_hidden_states_logprobs(
            hidden_states, lm_head, index, chunks, *transforms, support_sampling_mask = self, **kwargs,
        )

    def raw_logps(self, logits, index, temperature = 1.0, chunks = 4):
        # Logits from the forward already have scale / softcap applied; only temperature is applied here.
        flat_logits, flat_index = logits.reshape(-1, logits.shape[-1]), index.reshape(-1)
        rows = max(1, -(-flat_index.shape[0] // max(1, chunks)))
        out = []
        for a in range(0, flat_index.shape[0], rows):
            z = flat_logits[a : a + rows].to(torch.float32) / temperature
            target = flat_index[a : a + rows].to(z.device)
            dropped = ~self.keep(target, a, z.shape[-1])
            target = target.unsqueeze(-1)
            others = (z - z.gather(-1, target)).masked_fill(dropped, float("-inf"))
            others = others.scatter(-1, target, torch.finfo(others.dtype).min)
            out.append(-torch.nn.functional.softplus(torch.logsumexp(others, dim = -1)))
        return torch.cat(out).reshape(index.shape)


def grpo_sampling_mask_support(trainer, sampling_mask):
    """Candidate-set support for TRL's sampling_mask (vLLM >= 0.28); None for full-vocabulary rollout logprobs."""
    if sampling_mask is None or not getattr(trainer, "use_vllm", False) or grpo_truncated_support_setting() == "off":
        return None
    if grpo_rollout_logprobs_untruncated(trainer):
        return None
    return _SamplingMaskSupport(sampling_mask)
pass
RL_REPLACEMENTS["grpo_sampling_mask_support"] = grpo_sampling_mask_support


def grpo_rollouts_need_sampling_mask(trainer):
    """Banned-token rollouts: the untruncated patch reads post-ban logits, so use vLLM's own logprobs and sets."""
    if grpo_truncated_support_setting() == "off" \
            or not getattr(getattr(trainer, "vllm_generation", None), "return_sampling_mask", False):
        return False
    return any(_grpo_rollout_sampling_params(trainer, (
        "structured_outputs", "guided_decoding", "vllm_structured_outputs_regex", "vllm_guided_decoding_regex",
        "bad_words", "allowed_token_ids",
    )).values())
pass
RL_REPLACEMENTS["grpo_rollouts_need_sampling_mask"] = grpo_rollouts_need_sampling_mask


def _kept_set_chunk_forward(z, chunk_index, support, start = 0):
    if isinstance(support, _SamplingMaskSupport):
        keep = support.keep(chunk_index, start, z.shape[-1])
    else:
        top_k, top_p, min_p, triton_sampler, excluded_ids = support
        keep = _truncated_support_keep(z, chunk_index, top_k, top_p, min_p, triton_sampler, excluded_ids)
    index = chunk_index.unsqueeze(-1)
    selected = torch.gather(z, dim = -1, index = index)
    # Target excluded from the normaliser (softmax collapse), as _truncated_support_logps.
    others = (z - selected).masked_fill_(~keep, float("-inf"))
    others.scatter_(-1, index, torch.finfo(others.dtype).min)
    # Private FP32 scratch, logsumexp-shifted (infinite maxima included); keep z intact for sparse replay.
    maximum = others.amax(dim = -1)
    maximum.masked_fill_(maximum.abs() == math.inf, 0.0)
    lse_others = others.sub_(maximum[:, None]).exp_().sum(-1).log_().add_(maximum)
    del others
    logp = -torch.nn.functional.softplus(lse_others)
    # log sum_{kept} exp(z) = z_t + softplus(lse_others): p_j = exp(z_j - lse) on the kept set.
    lse = selected.squeeze(-1) - logp
    return logp, lse, keep


class _KeptSetLogprobs(torch.autograd.Function):
    # Saves per-row stats and the kept set (CSR ids with z, or a 1-bit mask); the kept set is detached.
    @staticmethod
    def forward(ctx, hidden_states, lm_head, lm_head_bias, index, bounds, transforms, support, fp32_out = False):
        device_type = lm_head.device.type
        ctx.fp32_out = fp32_out
        ctx.autocast_kwargs = dict(
            device_type = device_type,
            enabled = torch.is_autocast_enabled(device_type),
            dtype = torch.get_autocast_dtype(device_type),
            cache_enabled = torch.is_autocast_cache_enabled(),
        )
        logps, lses, kept = [], [], []
        # A trainable bias needs the dense backward.
        max_density = 0.0 if _kept_set_is_compiling() else _kept_set_sparse_max_density()
        sparse = max_density > 0.0 and not ctx.needs_input_grad[2]
        for a, b in zip(bounds[:-1], bounds[1:]):
            logits = _kept_set_logits(hidden_states[a:b], lm_head, lm_head_bias, fp32_out)
            z = _kept_set_transform(logits, *transforms)
            logits_dtype = logits.dtype
            # The softcap derivative needs the raw logits.
            raw = logits if sparse and transforms[2] != 0.0 else None
            del logits
            logp, lse, keep = _kept_set_chunk_forward(z, index[a:b].to(lm_head.device), support, a)
            logps.append(logp)
            lses.append(lse)
            saved = _kept_set_save(keep, sparse, z, raw, logits_dtype)
            del z, raw
            kept.append(saved if saved is not None else ("packed", _pack_bool_rows(keep)))
            del keep, saved
        logps = torch.cat(logps)
        # save_for_backward lets a retain_graph backward run twice and still frees the kept sets after a normal one.
        flat, layout = [], []
        for item in kept:
            if item[0] == "csr":
                _, counts, cols, z_vals, raw_vals, kept_dtype = item
                layout.append(("csr", len(flat), raw_vals is not None, kept_dtype))
                flat += [counts, cols, z_vals] + ([raw_vals] if raw_vals is not None else [])
            else:
                layout.append(("packed", len(flat)))
                flat.append(item[1])
        del kept
        ctx.save_for_backward(hidden_states, lm_head, lm_head_bias, index, torch.cat(lses), logps, *flat)
        ctx.kept_layout = layout
        ctx.max_density = max_density
        ctx.bounds = bounds
        ctx.transforms = transforms
        ctx.vocab = lm_head.shape[0]
        return logps.to(hidden_states.device)

    @staticmethod
    def backward(ctx, grad_logps):
        hidden_states, lm_head, lm_head_bias, index, lses, logps, *flat = ctx.saved_tensors
        kept_chunks = []
        for entry in ctx.kept_layout:
            if entry[0] == "csr":
                _, at, has_raw, kept_dtype = entry
                kept_chunks.append(
                    ("csr", flat[at], flat[at + 1], flat[at + 2], flat[at + 3] if has_raw else None, kept_dtype)
                )
            else:
                kept_chunks.append(("packed", flat[entry[1]]))
        del flat
        need_hidden, need_head, need_bias = ctx.needs_input_grad[:3]
        device = lm_head.device
        scale_multiply, scale_divide, softcapping, temperature = ctx.transforms
        grad_logps = grad_logps.to(device = device, dtype = torch.float32)
        grad_hidden = torch.empty_like(hidden_states) if need_hidden else None
        grad_head = None
        grad_bias = torch.zeros(lm_head_bias.shape, dtype = torch.float32, device = device) if need_bias else None
        head = None
        mm_out_dtype = hasattr(torch.ops.aten.mm, "dtype") and device.type == "cuda"
        from unsloth_zoo.out_of_memory import out_of_memory_errors
        from unsloth_zoo.rocm_build import is_rocm_torch
        from unsloth_zoo.rocm_gemm_ktail import token_parts

        def mm_float32(a, b):
            nonlocal mm_out_dtype
            if mm_out_dtype:
                try:
                    return torch.mm(a, b, out_dtype = torch.float32)
                except out_of_memory_errors():
                    raise
                except (TypeError, RuntimeError, NotImplementedError):
                    mm_out_dtype = False
            return torch.mm(a.float(), b.float())

        # A backward run inside an active autocast must not downcast these GEMMs.
        with torch.autocast(device_type = device.type, enabled = False):
            for (a, b), saved in zip(zip(ctx.bounds[:-1], ctx.bounds[1:]), kept_chunks):
                chunk_hidden_states = hidden_states[a:b]
                chunk_index = index[a:b].to(device)
                # Columns outside the kept set get zero gradient: dh = g_U @ W[U] over the chunk's union U of kept ids.
                ids = None
                z = logits = keep = packed = None
                rows = b - a
                if saved[0] == "csr":
                    counts, cols, z_vals, raw_vals, logits_dtype = saved[1:]
                    ids, local = torch.unique(cols, sorted = True, return_inverse = True)
                    width = ids.numel()
                    # W[U] and the R x |U| buffers must cost less than R x V: a short chunk under a wide head can exceed it.
                    logit_size = torch.empty((), dtype = logits_dtype).element_size()
                    head_bytes = 0
                    if need_hidden:
                        head_bytes = width * lm_head.shape[1] * lm_head.element_size()
                        if lm_head.dtype != logits_dtype and not ctx.fp32_out:
                            head_bytes += width * lm_head.shape[1] * logit_size
                    per_logit = z_vals.element_size() + 1 + logit_size \
                        + (raw_vals.element_size() if raw_vals is not None else 0)
                    if width > ctx.max_density * ctx.vocab or head_bytes + rows * width * per_logit > rows * ctx.vocab * per_logit:
                        # Full width from the saved z: no logits GEMM, dense dh GEMM.
                        ids, local, width = None, cols.long(), ctx.vocab
                    row_of = torch.repeat_interleave(
                        torch.arange(rows, device = device), counts.to(device), output_size = cols.numel(),
                    )
                    keep = torch.zeros((rows, width), dtype = torch.bool, device = device)
                    keep[row_of, local] = True
                    # Entries outside the kept set are masked out of p below; 0 keeps them finite.
                    z = torch.zeros((rows, width), dtype = z_vals.dtype, device = device)
                    z[row_of, local] = z_vals
                    if raw_vals is not None:
                        logits = torch.zeros((rows, width), dtype = raw_vals.dtype, device = device)
                        logits[row_of, local] = raw_vals
                    if ids is not None:
                        # The target is always kept, so it is in U.
                        chunk_index = torch.searchsorted(ids, chunk_index.to(ids.dtype))
                    del row_of, local, counts, cols, z_vals, raw_vals
                else:
                    packed = saved[1]
                del saved
                if not _kept_set_is_compiling():
                    stat = "kept_set_sparse_bwd" if ids is not None else "kept_set_dense_bwd"
                    _GRPO_TRUNCATED_SUPPORT_STATS[stat] = _GRPO_TRUNCATED_SUPPORT_STATS.get(stat, 0) + 1
                if z is None:
                    with torch.no_grad(), torch.autocast(**ctx.autocast_kwargs):
                        logits = _kept_set_logits(chunk_hidden_states, lm_head, lm_head_bias, ctx.fp32_out)
                    z = _kept_set_transform(logits, scale_multiply, scale_divide, softcapping, 1.0)
                    if temperature != 1.0:
                        z = z / temperature
                    logits_dtype = logits.dtype
                if softcapping != 0.0:
                    # The softcap derivative is taken in at least float32.
                    x = logits.to(torch.promote_types(logits.dtype, torch.float32))
                    if scale_multiply != 0.0:
                        x = x * scale_multiply
                    if scale_divide != 0.0:
                        x = x / scale_divide
                    tanh = torch.tanh(x / softcapping)
                    del x
                del logits
                if packed is not None:
                    keep = _unpack_bool_rows(packed, ctx.vocab)
                    del packed
                # d logp / dz_j = 1[j = t] - p_j over the kept set, 0 outside it; the target's 1 - p_t = -expm1(logp).
                p = torch.exp(z.sub_(lses[a:b].unsqueeze(-1))).masked_fill_(~keep, 0.0)
                del keep, z
                g = grad_logps[a:b].unsqueeze(-1)
                grad_z = p.mul_(-g)
                del p
                grad_z.scatter_(-1, chunk_index.unsqueeze(-1), -torch.expm1(logps[a:b]).unsqueeze(-1) * g)
                if temperature != 1.0:
                    grad_z = grad_z / temperature
                if softcapping != 0.0:
                    grad_z = grad_z * (1.0 - tanh * tanh)
                    del tanh
                if scale_divide != 0.0:
                    grad_z = grad_z / scale_divide
                if scale_multiply != 0.0:
                    grad_z = grad_z * scale_multiply
                # With fp32_out, gradient GEMMs run in the head dtype; float16 is rescaled so small gradients survive the cast.
                grad_scale = None
                if ctx.fp32_out:
                    from unsloth_zoo.fused_losses.chunked_logprob import half_logit_grad
                    grad_logits, grad_scale = half_logit_grad(grad_z, lm_head.dtype)
                else:
                    grad_logits = grad_z.to(logits_dtype)
                del grad_z
                if ids is not None:
                    # Gathered only for dh, after the probability / derivative buffers are gone.
                    head = None
                    if need_hidden:
                        head = lm_head.index_select(0, ids.long())
                        if head.dtype != grad_logits.dtype:
                            head = head.to(grad_logits.dtype)
                    half_to_float32 = grad_logits.dtype == torch.float16
                elif head is None:
                    head = lm_head if lm_head.dtype == grad_logits.dtype else lm_head.to(grad_logits.dtype)
                    half_to_float32 = grad_logits.dtype == torch.float16
                if need_hidden:
                    if grad_scale is not None:
                        grad_chunk = mm_float32(grad_logits, head) * grad_scale
                    elif half_to_float32 and hidden_states.dtype != torch.float16:
                        grad_chunk = mm_float32(grad_logits, head)
                    else:
                        grad_chunk = grad_logits @ head
                    grad_hidden[a:b] = grad_chunk.to(device = hidden_states.device, dtype = hidden_states.dtype)
                    del grad_chunk
                if ids is not None:
                    head = None
                if need_head:
                    x = chunk_hidden_states.to(device = device, dtype = grad_logits.dtype)
                    if grad_head is None:
                        same_dtype = lm_head.dtype == grad_logits.dtype and not half_to_float32
                        grad_head = torch.zeros(
                            lm_head.shape, device = device,
                            dtype = grad_logits.dtype if same_dtype else torch.float32,
                        )
                    if ids is not None:
                        # dW[U] += g_U^T @ x in row blocks, sized by the R x (V - |U|) logit gradients saved; ids are unique.
                        width, hidden_size = ids.numel(), x.shape[1]
                        upcast = grad_head.dtype != grad_logits.dtype or grad_scale is not None
                        per_id = grad_head.element_size() * (2 * hidden_size + rows if upcast else hidden_size)
                        room = rows * (ctx.vocab - width) * grad_logits.element_size()
                        # At least 256 rows per block, else a short chunk under a wide head could loop one row at a time.
                        block = min(width, max(256, room // per_id))
                        # ROCm's half-in / float32-out GEMM is a slow fallback, so the block is upcast there.
                        out_dtype_ok = mm_out_dtype and not is_rocm_torch(torch)
                        x_mm = x.float() if upcast and not out_dtype_ok else x
                        for start in range(0, width, block):
                            rows_at = (ids[start : start + block].long(),)
                            g_t = grad_logits[:, start : start + block].t()
                            update = grad_head[rows_at]
                            if upcast:
                                step = mm_float32(g_t, x_mm) if out_dtype_ok else torch.mm(g_t.float(), x_mm)
                                if grad_scale is not None:
                                    step.mul_(grad_scale)
                                update.add_(step)
                                del step
                            else:
                                for g_part, x_part in token_parts(g_t, x_mm):
                                    update.addmm_(g_part, x_part)
                                    del g_part, x_part
                            grad_head.index_put_(rows_at, update)
                            del rows_at, g_t, update
                        del x_mm
                    elif grad_scale is not None:
                        grad_head.add_(mm_float32(grad_logits.t(), x) * grad_scale)
                    elif grad_head.dtype == grad_logits.dtype:
                        for g_t, x_part in token_parts(grad_logits.t(), x):
                            grad_head.addmm_(g_t, x_part)
                            del g_t, x_part
                    elif half_to_float32:
                        grad_head.add_(mm_float32(grad_logits.t(), x))
                    else:
                        for g_t, x_part in token_parts(grad_logits.t(), x):
                            grad_head.add_(g_t @ x_part)
                            del g_t, x_part
                if need_bias:
                    # A trainable bias forces the packed (dense) route in forward.
                    grad_bias.add_(grad_logits.to(torch.float32).sum(0) * (1.0 if grad_scale is None else grad_scale))
                del grad_logits
        if need_head:
            grad_head = grad_head.to(lm_head.dtype)
        if need_bias:
            grad_bias = grad_bias.to(lm_head_bias.dtype)
        return grad_hidden, grad_head, grad_bias, None, None, None, None, None
pass


def grpo_kept_set_logprobs(
    hidden_states: torch.Tensor,
    lm_head: torch.Tensor,
    index: torch.Tensor,
    chunks: int = 4,
    logit_scale_multiply: float = 0.0,
    logit_scale_divide: float = 0.0,
    logit_softcapping: float = 0.0,
    temperature: float = 1.0,
    max_rows_per_chunk: int = 0,
    lm_head_bias: Optional[torch.Tensor] = None,
    support_top_k: int = 0,
    support_top_p: float = 1.0,
    support_min_p: float = 0.0,
    support_triton_sampler: bool = False,
    support_excluded_ids: Optional[torch.Tensor] = None,
    fp32_lm_head: bool = False,
    support_sampling_mask: Optional[_SamplingMaskSupport] = None,
    **unused,
) -> torch.Tensor:
    """Kept-set log-probs; saves no float32 logits. Not compiled: the fullgraph sort / cumsum loop can fail in Inductor."""
    # All Unsloth Zoo code licensed under AGPL3
    flat_hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_index = index.reshape(-1)
    n_rows = flat_hidden_states.shape[0]
    rows_cap = _kept_set_rows_per_chunk(lm_head.shape[0], max_rows_per_chunk)
    chunks = max(int(chunks), -(-n_rows // rows_cap), 1)
    chunks = max(1, min(chunks, n_rows))
    bounds = tuple((i * n_rows) // chunks for i in range(chunks + 1))
    transforms = (float(logit_scale_multiply), float(logit_scale_divide), float(logit_softcapping), float(temperature))
    support = (int(support_top_k), float(support_top_p), float(support_min_p), bool(support_triton_sampler), support_excluded_ids)
    if support_sampling_mask is not None:
        support = support_sampling_mask
    _GRPO_TRUNCATED_SUPPORT_STATS["kept_set_recompute"] = _GRPO_TRUNCATED_SUPPORT_STATS.get("kept_set_recompute", 0) + 1
    from unsloth_zoo.fused_losses.chunked_logprob import fp32_out_linear_ok
    # A 16-bit CUDA head projects with float32 output, avoiding an fp32 head copy.
    fp32_out = bool(fp32_lm_head) and fp32_out_linear_ok(lm_head)
    if fp32_lm_head and not fp32_out:
        lm_head = lm_head.to(torch.float32)
        if lm_head_bias is not None:
            lm_head_bias = lm_head_bias.to(torch.float32)
    autocast_off = torch.autocast(device_type = lm_head.device.type, enabled = False) if fp32_lm_head else None
    needs_grad = torch.is_grad_enabled() and (
        flat_hidden_states.requires_grad or lm_head.requires_grad
        or (lm_head_bias is not None and lm_head_bias.requires_grad)
    )
    from contextlib import nullcontext
    with autocast_off if autocast_off is not None else nullcontext():
        if needs_grad:
            logps = _KeptSetLogprobs.apply(
                flat_hidden_states, lm_head, lm_head_bias, flat_index, bounds, transforms, support, fp32_out,
            )
        else:
            out = []
            with torch.no_grad():
                for a, b in zip(bounds[:-1], bounds[1:]):
                    logits = _kept_set_logits(flat_hidden_states[a:b], lm_head, lm_head_bias, fp32_out)
                    z = _kept_set_transform(logits, *transforms)
                    del logits
                    logp, _, keep = _kept_set_chunk_forward(z, flat_index[a:b].to(lm_head.device), support, a)
                    del z, keep
                    out.append(logp.to(hidden_states.device))
            logps = torch.cat(out)
    return logps.reshape(hidden_states.shape[0], hidden_states.shape[1])
pass
RL_REPLACEMENTS["grpo_kept_set_logprobs"] = grpo_kept_set_logprobs


def grpo_chunked_hidden_states_logprobs(
    hidden_states: torch.Tensor,
    lm_head: torch.Tensor,
    index: torch.Tensor,
    chunks: int = 4,
    logit_scale_multiply: float = 0.0,
    logit_scale_divide: float = 0.0,
    logit_softcapping: float = 0.0,
    temperature: float = 1.0,
    max_rows_per_chunk: Optional[int] = None,
    lm_head_bias: Optional[torch.Tensor] = None,
    **extra_kwargs,
) -> torch.Tensor:
    # All Unsloth Zoo code licensed under AGPL3
    # No-grad scoring runs the same kernel, so a policy ratio starts at 1.
    from unsloth_zoo.fused_losses import chunked_logprob as _chunked_logprob
    if extra_kwargs.get("support_sampling_mask") is not None or (
        grpo_kept_set_requested(extra_kwargs) and os.environ.get("UNSLOTH_GRPO_KEPT_SET_RECOMPUTE", "1") != "0"
    ):
        if max_rows_per_chunk is None:
            env_rows = os.environ.get("UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK", "0").strip()
            max_rows_per_chunk = int(env_rows) if env_rows.isdigit() else 0
        kwargs = dict(extra_kwargs)
        kwargs.setdefault("fp32_lm_head", grpo_fp32_lm_head_default(lm_head))
        return grpo_kept_set_logprobs(
            hidden_states, lm_head, index, chunks,
            logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
            max_rows_per_chunk = max_rows_per_chunk, lm_head_bias = lm_head_bias, **kwargs,
        )
    if grpo_scorer_keeps_logits(extra_kwargs, lm_head = lm_head):
        kwargs = dict(extra_kwargs)
        if max_rows_per_chunk is not None:
            kwargs["max_rows_per_chunk"] = max_rows_per_chunk
        return chunked_hidden_states_selective_log_softmax(
            hidden_states, lm_head, index, chunks,
            logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
            lm_head_bias = lm_head_bias, fused_linear = False, **kwargs,
        )
    if max_rows_per_chunk is None:
        env_rows = os.environ.get("UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK", "0").strip()
        max_rows_per_chunk = int(env_rows) if env_rows.isdigit() else 0
    rows_per_chunk = None
    max_rows = max_rows_per_chunk if max_rows_per_chunk > 0 else None
    return _chunked_logprob.unsloth_chunked_logprobs(
        hidden_states, lm_head, index,
        temperature = temperature,
        logit_scale_multiply = logit_scale_multiply,
        logit_scale_divide = logit_scale_divide,
        logit_softcapping = logit_softcapping,
        lm_head_bias = lm_head_bias,
        rows_per_chunk = rows_per_chunk,
        max_rows_per_chunk = max_rows,
    )
pass

def calculate_pad_tokens_in_prompt(
    input_ids: torch.Tensor,
    logits_to_keep: int,
    pad_token_id: int
) -> torch.Tensor:
    if logits_to_keep >= input_ids.shape[1]:
        raise ValueError("logits_to_keep must be smaller than the sequence length.")

    prompt_section = input_ids[:, :-logits_to_keep]

    padding_mask = (prompt_section == pad_token_id)

    pad_token_counts = padding_mask.sum(dim=1)

    return pad_token_counts
pass
RL_REPLACEMENTS["calculate_pad_tokens_in_prompt"] = calculate_pad_tokens_in_prompt


def create_completion_attention_mask(
    completion_input_ids: torch.Tensor,
    left_pad_tokens_per_prompt: torch.Tensor,
    max_left_pad: int,
    pad_token_id: int,
    eos_rows: Optional[torch.Tensor] = None,
    real_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Masks prompt and pad tokens; eos_rows keep their first pad-id token (the EOS), real_mask replaces the id rule."""
    batch_size, completion_len = completion_input_ids.shape
    device = completion_input_ids.device

    num_tokens_to_mask = max_left_pad - left_pad_tokens_per_prompt

    indices = torch.arange(completion_len, device=device).unsqueeze(0)
    shift_mask = indices >= num_tokens_to_mask.unsqueeze(1)

    non_padding_mask = (completion_input_ids != pad_token_id)
    if real_mask is not None:
        non_padding_mask = real_mask.to(device = device, dtype = torch.bool)

    if eos_rows is not None:
        # Left packing puts pad-id tokens after the real ones, so the first past the start is the completion's EOS.
        pad_after_start = shift_mask & ~non_padding_mask
        first_pad = pad_after_start.int().argmax(dim = 1, keepdim = True)
        keep_eos = pad_after_start.any(dim = 1, keepdim = True) & eos_rows.to(device = device, dtype = torch.bool).reshape(-1, 1)
        non_padding_mask = non_padding_mask | ((indices == first_pad) & keep_eos)

    final_mask = shift_mask & non_padding_mask

    return final_mask
pass
RL_REPLACEMENTS["create_completion_attention_mask"] = create_completion_attention_mask


def grpo_trainer_eos_token_ids(trainer) -> set:
    processing_class = getattr(trainer, "processing_class", None)
    tokenizer = getattr(processing_class, "tokenizer", processing_class)
    eos_ids = set()
    for value in (
        getattr(trainer, "eos_token_ids", None),
        getattr(trainer, "eos_token_id", None),
        getattr(tokenizer, "eos_token_id", None),
    ):
        if isinstance(value, int):
            eos_ids.add(value)
        elif isinstance(value, (list, tuple, set)):
            eos_ids.update(v for v in value if isinstance(v, int))
    return eos_ids
pass
RL_REPLACEMENTS["grpo_trainer_eos_token_ids"] = grpo_trainer_eos_token_ids


def grpo_pad_is_eos_rows(
    trainer,
    completion_ids: torch.Tensor,
    completion_mask: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Rows whose completion ended in an EOS that shares the pad id; completion_ids must be before left packing."""
    processing_class = getattr(trainer, "processing_class", None)
    pad_token_id = getattr(processing_class, "pad_token_id", None)
    if pad_token_id is None:
        return None
    eos_ids = grpo_trainer_eos_token_ids(trainer)
    if pad_token_id not in eos_ids:
        return None
    # Only the first EOS ends the row: pad-id padding after another EOS id must not read as a second EOS.
    is_eos = torch.isin(completion_ids, torch.tensor(sorted(eos_ids), device = completion_ids.device))
    if torch.is_tensor(completion_mask) and completion_mask.shape == completion_ids.shape:
        is_eos = is_eos & completion_mask.to(device = completion_ids.device, dtype = torch.bool)
    first_eos = is_eos.int().argmax(dim = 1, keepdim = True)
    return is_eos.any(dim = 1) & (completion_ids.gather(1, first_eos).squeeze(1) == pad_token_id)
pass


# Rebuilds Qwen-style mm_token_type_ids after GRPO generation changes the sequence length.
def _unsloth_get_mm_token_id(processing_class, attr_name, token):
    tokenizer = getattr(processing_class, "tokenizer", processing_class)
    token_id = getattr(processing_class, attr_name, None)
    if token_id is None:
        token_id = getattr(tokenizer, attr_name, None)

    convert_tokens_to_ids = getattr(tokenizer, "convert_tokens_to_ids", None)
    if token_id is None and convert_tokens_to_ids is not None:
        token_id = convert_tokens_to_ids(token)

    if type(token_id) is int and token_id >= 0:
        if token_id != getattr(tokenizer, "unk_token_id", None):
            return token_id
    return None
pass


def _unsloth_fix_mm_token_type_ids(
    processing_class, input_ids, mm_token_type_ids = None, completion_ids = None
):
    image_token_id = _unsloth_get_mm_token_id(
        processing_class, "image_token_id", "<|image_pad|>"
    )
    video_token_id = _unsloth_get_mm_token_id(
        processing_class, "video_token_id", "<|video_pad|>"
    )

    if image_token_id is not None or video_token_id is not None:
        rebuilt = input_ids.new_zeros(input_ids.shape)
        if image_token_id is not None:
            rebuilt = rebuilt.masked_fill(input_ids == image_token_id, 1)
        if video_token_id is not None:
            rebuilt = rebuilt.masked_fill(input_ids == video_token_id, 2)
        return rebuilt

    if (
        mm_token_type_ids is not None
        and completion_ids is not None
        and mm_token_type_ids.shape[0] == input_ids.shape[0]
        and mm_token_type_ids.shape[1] + completion_ids.shape[1] == input_ids.shape[1]
    ):
        return torch.cat(
            [mm_token_type_ids, mm_token_type_ids.new_zeros(completion_ids.shape)],
            dim = 1,
        )
    return mm_token_type_ids
pass

def left_pack_padding(tensor: torch.Tensor, pad_id: int) -> torch.Tensor:
    mask = (tensor != pad_id)
    # stable=True since the binary mask is unordered.
    sorted_indices = torch.argsort(mask, dim=1, descending=True, stable=True)
    packed_tensor = torch.gather(tensor, 1, sorted_indices)
    return packed_tensor
pass
RL_REPLACEMENTS["left_pack_padding"] = left_pack_padding


def grpo_prompt_real_mask(
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    logits_to_keep: int,
    pad_token_id: int,
    eos_token_ids = None,
    host_read: bool = True,
) -> Optional[torch.Tensor]:
    """Mask that keeps real tokens sharing the pad id; None when the id rule suffices, unless host_read is False."""
    if (
        pad_token_id is None
        or not torch.is_tensor(attention_mask)
        or attention_mask.shape != input_ids.shape
        or logits_to_keep >= input_ids.shape[1]
    ):
        return None
    if eos_token_ids is not None and pad_token_id not in eos_token_ids:
        # Right padding cannot precede another completion token, so a pad id that does was sampled and must stay.
        if logits_to_keep < 2:
            return None
        ids = input_ids[:, -logits_to_keep:]
        keep = attention_mask[:, -logits_to_keep:].to(device = ids.device, dtype = torch.bool)
        pad = ids == pad_token_id
        pos = torch.arange(logits_to_keep, device = ids.device)
        last = torch.where(pad, -1, pos).amax(dim = 1, keepdim = True)
        inside = pad & keep & (pos < last)
        if host_read and not bool(inside.any()):
            return None
        real = input_ids != pad_token_id
        real[:, -logits_to_keep:] |= inside
        return real
    real = input_ids != pad_token_id
    pad_kept = (~real) & attention_mask.to(device = input_ids.device, dtype = torch.bool)
    if host_read and not bool(pad_kept.any()):
        return None
    return real | pad_kept
pass
RL_REPLACEMENTS["grpo_prompt_real_mask"] = grpo_prompt_real_mask
# The name Unsloth's old / ref scorer probes: present only where the mask covers the completion too.
grpo_real_token_mask = grpo_prompt_real_mask


def align_logprobs_with_mask(
    logprob_tensor: torch.Tensor,
    attention_mask: torch.Tensor,
    pad_value: float = 0.0
) -> torch.Tensor:
    """Aligns logprobs to the mask: each row starts at its first nonzero mask column; a gather avoids a host sync."""

    device = logprob_tensor.device
    logprob_seq_len = logprob_tensor.shape[1]
    mask_seq_len = attention_mask.shape[1]

    if logprob_seq_len == 0:
        return torch.full(attention_mask.shape, fill_value=pad_value, dtype=logprob_tensor.dtype, device=device)

    left_pad_counts = torch.argmax(attention_mask, dim=1)

    src = torch.arange(mask_seq_len, device=device).unsqueeze(0) - left_pad_counts.unsqueeze(1)
    valid = (src >= 0) & (src < logprob_seq_len)
    aligned = logprob_tensor.gather(1, src.clamp(0, logprob_seq_len - 1))
    return aligned.masked_fill(~valid, pad_value)

RL_REPLACEMENTS["align_logprobs_with_mask"] = align_logprobs_with_mask

def align_completion_tool_mask(
    tool_mask: torch.Tensor,
    completion_mask: torch.Tensor,
) -> torch.Tensor:
    if tool_mask is None:
        return completion_mask
    if tool_mask.shape[0] != completion_mask.shape[0]:
        raise ValueError("tool_mask batch size must match completion_mask batch size.")

    tool_mask = tool_mask.to(device=completion_mask.device)
    if tool_mask.shape == completion_mask.shape:
        aligned_tool_mask = tool_mask
    else:
        aligned_tool_mask = align_logprobs_with_mask(
            tool_mask,
            completion_mask,
            pad_value=0,
        )
    return completion_mask * aligned_tool_mask.to(dtype=completion_mask.dtype)
pass
RL_REPLACEMENTS["align_completion_tool_mask"] = align_completion_tool_mask

def autotune_batch_and_chunks(
    total_input_rows,
    seq_len,
    hidden_size,
    vocab_size,
    dtype_bytes=16,
    multiplier=None
):
    if multiplier is None:
        final_m = max(4, seq_len // 4096)
    else:
        final_m = multiplier

    if torch.cuda.is_available():
        # Body is copied into the generated trainer, hence the local import.
        try:
            from unsloth_zoo.memory_budget import cuda_usable_bytes
            free_bytes = cuda_usable_bytes()
        except Exception:
            free_bytes, _ = torch.cuda.mem_get_info()
        limit_gb = (free_bytes / (1024**3))*.80
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        total_mem = torch.xpu.get_device_properties(0).total_memory
        reserved_mem = torch.xpu.memory_reserved()
        free_bytes = total_mem - reserved_mem
        limit_gb = (free_bytes / (1024**3)) * 0.80
    else:
        limit_gb = 8.0

    bytes_to_gb = 1024**3

    b_vals = torch.arange(total_input_rows, 0, -1, device='cpu', dtype=torch.float32)

    hidden_gb = (b_vals * seq_len * hidden_size * dtype_bytes) / bytes_to_gb

    base_logits = ((b_vals/total_input_rows) * b_vals * seq_len * vocab_size * dtype_bytes) / bytes_to_gb
    logits_gb = base_logits / final_m

    total_mem_gb = hidden_gb + logits_gb

    valid_mask = total_mem_gb <= limit_gb
    valid_indices = torch.nonzero(valid_mask, as_tuple=False)

    if valid_indices.shape[0] == 0:
        # Capped at the row count: unsloth's no-grad pass divides rows by this without max(1, ...).
        return max(1, min(4, total_input_rows)), final_m

    best_idx = valid_indices[0].item()
    final_b = int(b_vals[best_idx].item())

    return final_b, final_m

RL_REPLACEMENTS["grpo_autotune_batch_and_chunks"] = autotune_batch_and_chunks


def grpo_update_SamplingParams(SamplingParams, generation_kwargs, vllm_sampling_params = None):
    good_sampling_params_keys = inspect.signature(SamplingParams).parameters.keys()

    new_generation_kwargs = {}
    for key in generation_kwargs.keys():
        if key in good_sampling_params_keys:
            new_generation_kwargs[key] = generation_kwargs[key]
    generation_kwargs = new_generation_kwargs

    if vllm_sampling_params is not None:
        for key in good_sampling_params_keys:
            if hasattr(vllm_sampling_params, key):
                overwrited_key = getattr(vllm_sampling_params, key)
                if overwrited_key is not None and (type(overwrited_key) in (list, tuple,) and len(overwrited_key) != 0):
                    generation_kwargs[key] = overwrited_key
    return generation_kwargs
pass
RL_REPLACEMENTS["grpo_update_SamplingParams"] = grpo_update_SamplingParams


def sanitize_logprob(logprob):
    """Local port of trl.scripts.vllm_serve.sanitize_logprob."""
    value = logprob.logprob
    if math.isnan(value):
        logging.getLogger(__name__).warning(
            f"Generated NaN logprob, token logprob '{logprob}' will be ignored"
        )
        return None
    return value

RL_REPLACEMENTS["sanitize_logprob"] = sanitize_logprob
def grpo_compute_loss(
    ref,
    new,
    old,
    sampling_per_token_logps,
    input_ids,
    mask,
    beta,
    advantages,
    **kwargs
):
    # All Unsloth Zoo code licensed under AGPL3
    loss_type = kwargs.get("loss_type", "grpo")
    epsilon_low = kwargs.get("epsilon_low", 0.2)
    epsilon_high = kwargs.get("epsilon_high", 0.2)
    max_completion_length = kwargs.get("max_completion_length", 8192)
    delta = kwargs.get("delta", None)
    importance_sampling_level = kwargs.get("importance_sampling_level", "token")
    num_items_in_batch = kwargs.get("num_items_in_batch", None)
    current_gradient_accumulation_steps = kwargs.get("current_gradient_accumulation_steps", 1)
    steps_per_generation = kwargs.get("steps_per_generation", None)
    num_processes = kwargs.get("num_processes", 1)
    use_vllm = kwargs.get("use_vllm", False)
    # The off-policy mask uses vLLM logprobs even when this is off; it gates the IS ratio on the loss.
    vllm_importance_sampling_correction = kwargs.get("vllm_importance_sampling_correction", False)
    vllm_importance_sampling_mode = kwargs.get("vllm_importance_sampling_mode", "sequence_mask")
    vllm_importance_sampling_cap = kwargs.get("vllm_importance_sampling_cap", 2.0)
    vllm_importance_sampling_clip_min = kwargs.get("vllm_importance_sampling_clip_min", None)
    vllm_importance_sampling_clip_max = kwargs.get("vllm_importance_sampling_clip_max", 3.0)
    get_sapo_token_loss = kwargs.get("get_sapo_token_loss", None)
    sapo_temperature_pos = kwargs.get("sapo_temperature_pos", 1.0)
    sapo_temperature_neg = kwargs.get("sapo_temperature_neg", 1.05)
    get_gamma_weights = kwargs.get("get_gamma_weights", None)
    vespo_k_pos = kwargs.get("vespo_k_pos", 2.0)
    vespo_lambda_pos = kwargs.get("vespo_lambda_pos", 3.0)
    vespo_k_neg = kwargs.get("vespo_k_neg", 3.0)
    vespo_lambda_neg = kwargs.get("vespo_lambda_neg", 2.0)
    get_off_policy_mask = kwargs.get("get_off_policy_mask", None)
    off_policy_mask_threshold  = kwargs.get("off_policy_mask_threshold", None)
    # TRL top_entropy_quantile: masks the policy term, not the KL.
    entropy_mask = kwargs.get("entropy_mask", None)
    # Parsed (option, lower_log, upper) tuples from grpo_parse_rollout_rs, or None.
    rollout_rs = kwargs.get("rollout_rs", None)
    # Per-completion weights normalised over the whole generation batch; replaces the loss_type normaliser.
    sample_weight = kwargs.get("sample_weight", None)
    # Full micro-batch counts when zero-advantage rows were skipped, so the normaliser is unchanged.
    full_batch_rows = kwargs.get("full_batch_rows", None)
    full_batch_tokens = kwargs.get("full_batch_tokens", None)
    use_bias_correction_kl = kwargs.get("use_bias_correction_kl", False)
    # UNSLOTH_GRPO_KL_CAP: "clamp" caps k3 at 10, "linear" continues it by its tangent, "none" adds no cap.
    kl_cap = kwargs.get("kl_cap", "clamp")
    # StableReinforce (Tinker): coef * KL(sampler || policy) on the sampled tokens; 0 is off.
    sampler_kl_coef = kwargs.get("sampler_kl_coef", 0.0)
    sampler_kl_estimator = kwargs.get("sampler_kl_estimator", "k1")
    # With rollout logps as pi_old, the raw logps only mark tokens the engine left unscored (nan).
    sampler_kl_valid = None
    if sampler_kl_coef != 0.0 and kwargs.get("rollout_logps_as_old", False) and sampling_per_token_logps is not None:
        sampler_kl_valid = ~torch.isnan(sampling_per_token_logps)
        sampling_per_token_logps = None
    # loss_type="reinforce": per-token score-centering term (arXiv 2609.20807), [B, T] with gradient.
    score_centering_correction = kwargs.get("score_centering_correction", None)
    input_ids = input_ids.unsqueeze(-1)

    importance_sampling_ratio = None
    # Bool (B, T) keep mask from rollout_rs; None when rejection is off.
    rs_keep = None

    # Masked columns may disagree between logp paths: exp can overflow to inf, and inf * 0 is nan.
    if mask is not None:
        _keep = mask.to(torch.bool)
        new = torch.where(_keep, new, 0.0)
        if old is not None: old = torch.where(_keep, old, 0.0)
        if ref is not None: ref = torch.where(_keep, ref, 0.0)

    if advantages.dim() == 1:
        advantages = advantages.unsqueeze(1)

    if off_policy_mask_threshold is not None:
        # new.detach() mirrors TRL's default when old is None: a zero-KL mask that keeps all.
        off_policy_mask = get_off_policy_mask(
            advantages=advantages,
            per_token_logps=new,
            sampling_per_token_logps=sampling_per_token_logps if sampling_per_token_logps is not None else (old if old is not None else new.detach()),
            mask=mask,
            off_policy_threshold=off_policy_mask_threshold,
        )

    with torch.no_grad():
        if use_vllm and sampling_per_token_logps is not None and vllm_importance_sampling_correction:
            # Match TRL: aggregate log-ratios then exp (product), not sum of exp ratios.
            importance_sampling_ratio = (old - sampling_per_token_logps) * mask
            # Unscored vLLM tokens arrive as nan and nan * 0 survives the mask: ratio 1, as TRL does.
            importance_sampling_ratio = torch.nan_to_num(importance_sampling_ratio, nan = 0.0)

            if vllm_importance_sampling_mode in ["sequence_mask", "sequence_truncate"]:
                importance_sampling_ratio = importance_sampling_ratio.sum(dim=-1, keepdim=True)
            elif vllm_importance_sampling_mode in ["geometric_mask", "geometric_truncate"]:
                # Geometric mean of the token ratios (verl seq_mean_k1): the product blows up on long rows.
                importance_sampling_ratio = importance_sampling_ratio.sum(dim=-1, keepdim=True) / mask.sum(dim=-1, keepdim=True).clamp(min=1.0)

            # Bounded like verl (SAFETY_BOUND): log ratios past ~88 overflow float32 exp to inf.
            importance_sampling_ratio = torch.exp(torch.clamp(importance_sampling_ratio, min = -20.0, max = 20.0))

            if vllm_importance_sampling_mode in ["token_truncate", "sequence_truncate", "geometric_truncate"]:
                importance_sampling_ratio = torch.clamp(
                    importance_sampling_ratio, 
                    min=vllm_importance_sampling_clip_min,
                    max=vllm_importance_sampling_clip_max
                )
            elif vllm_importance_sampling_mode in ["token_mask", "sequence_mask", "geometric_mask"]:
                min_val = (
                    vllm_importance_sampling_clip_min
                    if vllm_importance_sampling_clip_min is not None
                    else -math.inf
                )

                max_val = (
                    vllm_importance_sampling_clip_max
                    if vllm_importance_sampling_clip_max is not None
                    else math.inf
                )

                invalid_mis_mask = (importance_sampling_ratio < min_val) | (
                        importance_sampling_ratio > max_val
                )

                importance_sampling_ratio = importance_sampling_ratio.masked_fill(
                        invalid_mis_mask, value=0.0
                )
            else:
                raise ValueError(
                        f"Unknown vLLM importance sampling mode: {vllm_importance_sampling_mode}. Possible values are 'token_truncate', 'token_mask', 'sequence_truncate', 'sequence_mask', 'geometric_truncate' and 'geometric_mask'."
                )

        # verl compute_rollout_rejection_mask: rejected tokens leave policy and KL terms, not the default normaliser.
        rs_log_ratio = None
        if rollout_rs is not None:
            if use_vllm and sampling_per_token_logps is not None and vllm_importance_sampling_correction:
                rs_log_ratio = old - sampling_per_token_logps
            elif kwargs.get("rollout_logps_as_old", False) and old is not None:
                rs_log_ratio = new.detach() - old
        rs_fixed_keep = kwargs.get("rollout_rs_keep", None)
        if rs_log_ratio is not None and rs_fixed_keep is not None:
            # Apply the caller's keep mask, not a second threshold decision that float rounding can flip.
            rs_keep = rs_fixed_keep.to(device = rs_log_ratio.device, dtype = torch.bool)
            if importance_sampling_ratio is not None:
                importance_sampling_ratio = torch.where(rs_keep, importance_sampling_ratio, 0.0)
        elif rs_log_ratio is not None:
            rs_log_ratio = torch.clamp(torch.nan_to_num(rs_log_ratio * mask, nan = 0.0), min = -20.0, max = 20.0)
            rs_mask = mask.to(rs_log_ratio.dtype)
            rs_count = rs_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
            rs_keep = torch.ones_like(rs_log_ratio)
            for rs_option, rs_lower, rs_upper in rollout_rs:
                if rs_option.endswith("k1"):
                    rs_stat = -rs_log_ratio
                elif rs_option.endswith("k2"):
                    rs_stat = 0.5 * rs_log_ratio * rs_log_ratio
                else:
                    rs_stat = torch.expm1(rs_log_ratio) - rs_log_ratio
                rs_stat = rs_stat * rs_mask
                if rs_option.startswith("seq_sum"):
                    rs_stat = rs_stat.sum(dim=-1, keepdim=True)
                elif rs_option.startswith("seq_mean"):
                    rs_stat = rs_stat.sum(dim=-1, keepdim=True) / rs_count
                elif rs_option.startswith("seq_max"):
                    # k2, k3 >= 0 and masked entries are 0, so this is the masked max.
                    rs_stat = rs_stat.amax(dim=-1, keepdim=True)
                if rs_lower is not None:
                    rs_pass = (rs_stat >= rs_lower) & (rs_stat <= rs_upper)
                else:
                    rs_pass = rs_stat <= rs_upper
                rs_keep = rs_keep * rs_pass.to(rs_keep.dtype)
            rs_keep = rs_keep > 0
            if importance_sampling_ratio is not None:
                # Select, not multiply: an unclipped ratio can overflow to inf and inf * 0 is nan.
                importance_sampling_ratio = torch.where(rs_keep, importance_sampling_ratio, 0.0)
    pass

    # Must detach when old is None: exp(new - new.detach()) == 1 but keeps grads correct.
    if old is not None:
        log_ratio = new - old
    else:
        log_ratio = new - new.detach()
    if kwargs.get("rollout_logps_as_old", False):
        # The rollout gap can pass 88 nats (float32 exp overflow); verl clamps to [-20, 20] too.
        log_ratio = torch.clamp(log_ratio, min = -20.0, max = 20.0)

    # Select before exp: an overflowing exp on a rejected token would backprop inf * 0 = nan.
    ratio_log_ratio = log_ratio
    ratio_mask = mask
    if rs_keep is not None:
        ratio_log_ratio = torch.where(rs_keep, log_ratio, 0.0)
        ratio_mask = mask * rs_keep.to(mask.dtype)

    if importance_sampling_level == "token":
        log_importance_weights = ratio_log_ratio
    elif importance_sampling_level == "sequence":
        log_importance_weights = (ratio_log_ratio * ratio_mask).sum(-1) / ratio_mask.sum(-1).clamp(min=1.0)
        log_importance_weights = log_importance_weights.unsqueeze(-1)
    else:
        raise ValueError(
            f"Unknown importance sampling level: {importance_sampling_level}. Possible values are 'token' "
            "and 'sequence'."
        )

    # Last fp32 input with finite exp: past it, a clipped token's backward is 0 * inf = NaN.
    # Clamp after sequence reduction, not per token; +/-20 would wrongly clip representable terms.
    if old is not None and log_importance_weights.dtype == torch.float32:
        limit = 88.72283172607422
        log_importance_weights = torch.where(log_importance_weights > limit, limit, log_importance_weights)
    coef_1 = torch.exp(log_importance_weights)

    # Reverse KL: low-variance low-bias estimator as used in the GRPO paper.
    if beta != 0.0:
        # Keep expm1 finite (TRL does not clamp).
        kl_log_ratio = torch.clamp(ref - new, min = -20.0, max = 20.0)
        if kl_cap == "linear" and not use_bias_correction_kl:
            # k3(2.6108686381498756) = 10, and the slope there is 12.61086863814987.
            kl_x = torch.clamp(kl_log_ratio, max = 2.6108686381498756)
            kl_i = torch.expm1(kl_x) - kl_x + 12.61086863814987 * (kl_log_ratio - kl_x)
        else:
            kl_i = torch.expm1(kl_log_ratio) - kl_log_ratio
        # TRL #8664: pre-clamp non-detached per-token ratio at any level, before the loss_type dispatch.
        if use_bias_correction_kl:
            # Sequence coef_1 is the mean; clamp the per-token exp (past ~88 nats inf * 0 backprops nan).
            kl_i = kl_i * (coef_1 if importance_sampling_level == "token"
                           else torch.exp(torch.clamp(ratio_log_ratio, min = -20.0, max = 20.0)))
        # Clamp after correction so a saturated KL also stops the ratio's gradient.
        if kl_cap == "clamp" or (kl_cap == "linear" and use_bias_correction_kl):
            kl_i = torch.clamp(kl_i, min = -10.0, max = 10.0)
    else:
        if importance_sampling_level == "sequence":
            kl_i = new.new_zeros(new.size(0), 1)
        else:
            kl_i = torch.zeros_like(new)

    if loss_type == "cispo":
        clamped_ratios = torch.clamp(coef_1, max=epsilon_high).detach()
        loss_i = -clamped_ratios * advantages * new
    elif loss_type in ["grpo", "bnpo", "dr_grpo", "dapo", "luspo"]:
        coef_2 = torch.clamp(coef_1, 1 - epsilon_low, 1 + epsilon_high)

        if delta is not None:
            loss_1 = torch.clamp(coef_1, max=delta) * advantages
        else:
            loss_1 = coef_1 * advantages
        pass
        loss_2 = coef_2 * advantages
        loss_i = -torch.min(loss_1, loss_2)
    elif loss_type == "sapo":
        temperatures = torch.where(advantages > 0, sapo_temperature_pos, sapo_temperature_neg)
        soft_coef_1 = torch.sigmoid(temperatures * (coef_1 - 1)) * 4 / temperatures
        loss_i = -soft_coef_1 * advantages
    elif loss_type == "vespo":
        if get_gamma_weights is None:
            raise Exception("vespo is only available in TRL 1.0.0+")
        # TRL >= 1.18 keeps only tokens with IS ratio > 0; a neutral IS factor of 1 makes TRL < 1.18 match.
        vespo_mask = ratio_mask
        vespo_is_ratio = importance_sampling_ratio
        if importance_sampling_ratio is not None:
            vespo_keep = importance_sampling_ratio > 0
            vespo_mask = ratio_mask * vespo_keep.to(ratio_mask.dtype)
            vespo_is_ratio = torch.where(vespo_keep, importance_sampling_ratio, 1.0)
        phi_seq = get_gamma_weights(
            advantages=advantages,
            log_ratio_per_token=ratio_log_ratio,
            mask=vespo_mask,
            importance_sampling_ratio=vespo_is_ratio,
            k_pos=vespo_k_pos,
            lambda_pos=vespo_lambda_pos,
            k_neg=vespo_k_neg,
            lambda_neg=vespo_lambda_neg,
        )
        loss_i = -phi_seq * advantages * new * vespo_mask
    elif loss_type == "reinforce":
        # verl compute_policy_loss_reinforce: -sg[w] * A * log pi, no PPO clip.
        with torch.no_grad():
            if kwargs.get("rollout_logps_as_old", False) and old is not None:
                reinforce_log_w = torch.nan_to_num((new.detach() - old) * mask, nan = 0.0)
                # Aggregate first, then bound, as verl does.
                if vllm_importance_sampling_mode in ["sequence_mask", "sequence_truncate"]:
                    reinforce_log_w = reinforce_log_w.sum(dim = -1, keepdim = True)
                elif vllm_importance_sampling_mode in ["geometric_mask", "geometric_truncate"]:
                    reinforce_log_w = reinforce_log_w.sum(dim = -1, keepdim = True) / mask.sum(dim = -1, keepdim = True).clamp(min = 1.0)
                reinforce_w = torch.exp(torch.clamp(reinforce_log_w, min = -20.0, max = 20.0))
                if vllm_importance_sampling_mode in ["token_truncate", "sequence_truncate", "geometric_truncate"]:
                    reinforce_w = torch.clamp(reinforce_w, min = vllm_importance_sampling_clip_min, max = vllm_importance_sampling_clip_max)
                else:
                    reinforce_low = vllm_importance_sampling_clip_min if vllm_importance_sampling_clip_min is not None else -math.inf
                    reinforce_high = vllm_importance_sampling_clip_max if vllm_importance_sampling_clip_max is not None else math.inf
                    reinforce_w = torch.where(
                        (reinforce_w >= reinforce_low) & (reinforce_w <= reinforce_high), reinforce_w, 0.0,
                    )
            elif importance_sampling_ratio is not None:
                reinforce_w = importance_sampling_ratio
            else:
                reinforce_w = torch.ones_like(new)
        loss_i = -reinforce_w * advantages * new
        if score_centering_correction is not None:
            # Added after the IS weight (verl): an IcePop-zeroed token keeps its centering term.
            loss_i = loss_i + advantages * torch.where(mask.to(torch.bool), score_centering_correction, 0.0)
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    if off_policy_mask_threshold is not None:
        loss_i = loss_i * off_policy_mask

    if entropy_mask is not None:
        loss_i = loss_i * entropy_mask

    if use_vllm and sampling_per_token_logps is not None and vllm_importance_sampling_correction:
        # vespo applies the IS ratio inside get_gamma_weights, reinforce in its own branch.
        if loss_type not in ("vespo", "reinforce"):
            loss_i = loss_i * importance_sampling_ratio
        with torch.no_grad():
            delta = torch.abs(old - sampling_per_token_logps)
            delta = delta * mask
            # Zeroed rather than filtered like TRL, to keep the returned shape.
            delta = torch.nan_to_num(delta, nan = 0.0, posinf = math.inf)
            flat_is_ratio = importance_sampling_ratio * mask
    else:
        delta = torch.tensor([]).detach()
        flat_is_ratio = torch.tensor([]).detach()
    if beta != 0.0:
        loss_i = loss_i + beta * kl_i
    if sampler_kl_coef != 0.0:
        # Not IS-weighted: the tokens are already drawn from the sampler.
        if sampling_per_token_logps is not None:
            sampler_logps = sampling_per_token_logps
        elif old is not None:
            sampler_logps = old
        else:
            sampler_logps = new.detach()
        # Unscored vLLM tokens (nan) and masked columns add no value and no gradient.
        sampler_valid = ~torch.isnan(sampler_logps)
        if sampler_kl_valid is not None:
            sampler_valid = sampler_valid & sampler_kl_valid
        if mask is not None:
            sampler_valid = sampler_valid & mask.to(torch.bool)
        sampler_logps = torch.where(sampler_valid, sampler_logps, new.detach())
        sampler_log_ratio = torch.clamp(new - sampler_logps, min = -20.0, max = 20.0)
        if sampler_kl_estimator == "k3":
            # r - 1 - log r with r = p / q: >= 0, gradient (r - 1) * grad log p.
            sampler_kl_i = torch.expm1(sampler_log_ratio) - sampler_log_ratio
        else:
            # k1 = log q - log p: gradient -grad log p on every sampled token.
            sampler_kl_i = -sampler_log_ratio
        loss_i = loss_i + sampler_kl_coef * torch.where(sampler_valid, sampler_kl_i, 0.0)
    if rs_keep is not None:
        # Select, so an inf or nan on a rejected token neither reaches the loss nor makes a nan gradient.
        loss_i = torch.where(rs_keep, loss_i, 0.0)

    mask = mask.to(torch.float32)
    n_mask_per_reward = mask.sum(1)
    # UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE=retained: grpo / sapo / bnpo divide by the kept tokens only.
    norm_mask = mask
    if kwargs.get("rollout_rs_retained", False) and rs_keep is not None:
        norm_mask = mask * rs_keep.to(mask.dtype)

    # https://github.com/huggingface/trl/blob/e8b8499f1f8d76838155b515e414ee98f757d6d5/trl/trainer/grpo_trainer.py#L1624
    if sample_weight is not None:
        # Same process / accumulation rescale as the dapo branch, whose weights are 1 / num_items_in_batch.
        normalizer = 1.0 / num_processes
        if steps_per_generation:
            normalizer = normalizer * current_gradient_accumulation_steps / steps_per_generation
        loss = (loss_i * mask * sample_weight.to(loss_i.dtype).unsqueeze(-1)).sum() / normalizer
    elif loss_type in ["grpo", "sapo"]:
        loss = (loss_i * mask).sum(-1) / norm_mask.sum(-1).clamp(min=1.0)
        loss = loss.mean() if full_batch_rows is None else loss.sum() / full_batch_rows
        loss = loss / current_gradient_accumulation_steps
    elif loss_type == "bnpo":
        # BNPO uses the local micro-batch token count even when TRL supplies a global count.
        n_tokens = norm_mask.sum() if full_batch_tokens is None else full_batch_tokens
        loss = (loss_i * mask).sum() / n_tokens.clamp(min=1.0)
        loss = loss / current_gradient_accumulation_steps
    elif loss_type == "dr_grpo":
        n_rows = loss_i.size(0) if full_batch_rows is None else full_batch_rows
        loss = (loss_i * mask).sum() / (n_rows * max_completion_length)
        loss = loss / current_gradient_accumulation_steps
    elif loss_type in ["cispo", "dapo", "vespo"]:
        # Floor at 1 like TRL: a fully masked batch (mask_truncated_completions) is 0/0 = nan otherwise.
        if torch.is_tensor(num_items_in_batch):
            normalizer = num_items_in_batch.clamp(min = 1.0) / num_processes
        else:
            normalizer = max(float(num_items_in_batch), 1.0) / num_processes
        # num_items_in_batch spans the whole generation batch; rescale to one accumulation window like TRL.
        if steps_per_generation:
            normalizer = normalizer * current_gradient_accumulation_steps / steps_per_generation
        loss = (loss_i * mask).sum() / normalizer
    elif loss_type == "reinforce":
        # verl seq-mean-token-sum: token sum per completion, mean over all rows of the micro-batch.
        n_rows = loss_i.size(0) if full_batch_rows is None else full_batch_rows
        loss = (loss_i * mask).sum() / n_rows
        loss = loss / current_gradient_accumulation_steps
    elif loss_type == "luspo":
        # loss_i is (B, T) unless sequence level with beta 0, so mask elementwise (TRL >= 1.10).
        loss = (loss_i * mask).sum(-1)
        loss = loss.mean() if full_batch_rows is None else loss.sum() / full_batch_rows
        normalizer = current_gradient_accumulation_steps
        loss = loss / normalizer
    else:
        raise ValueError(f"Unknown loss type: {loss_type}")

    # Token-mean as in TRL; rejected tokens add no KL but still count in the denominator.
    kl_metric = kl_i if rs_keep is None or beta == 0.0 else torch.where(rs_keep, kl_i, 0.0)
    with torch.inference_mode():
        completion_length = n_mask_per_reward.mean()
        mean_kl = (kl_metric * mask).sum() / n_mask_per_reward.sum().clamp(min = 1.0)
    return loss, completion_length, mean_kl, delta, flat_is_ratio, coef_1, mask
pass
RL_REPLACEMENTS["grpo_compute_loss"]      = grpo_compute_loss
# Capability flags read by unsloth.
GRPO_SAMPLER_KL = True
GRPO_TOKEN_ADVANTAGES = True
# A bare decorator leaves cache exhaustion fatal under fullgraph.
RL_REPLACEMENTS["grpo_compute_loss_slow"] = \
    f"from unsloth_zoo.temporary_patches.utils import torch_compile_with_fallback\n"\
    f"@torch_compile_with_fallback(dynamic = True, fullgraph = True, options = torch_compile_options)\n"\
    f"{inspect.getsource(grpo_compute_loss)}"
RL_REPLACEMENTS["grpo_compute_loss_slow"] = \
    RL_REPLACEMENTS["grpo_compute_loss_slow"].replace(
        "def grpo_compute_loss",
        "def grpo_compute_loss_slow",
)

class UnslothEfficientGRPO(torch.autograd.Function):
    # All Unsloth Zoo code licensed under AGPL3
    @staticmethod
    def forward(ctx, _new_logps, _old_logps, _ref_logps, _sampling_per_token_logps, lm_head, _input_ids, _mask, _advantages, beta, scaler = None, n_chunks = 1, extra_kwargs=None, upstream_scale = None, _sc_correction = None):
        if extra_kwargs is None:
            extra_kwargs = {}
        def compute_loss(new_logps, old_logps, ref_logps, sampling_per_token_logps, input_ids, mask, advantages, scaling, sc_correction = None):
            sc_kwargs = {} if sc_correction is None else {"score_centering_correction": sc_correction}
            loss, completion_length, mean_kl, delta, flat_is_ratio, coef_1, _mask  = grpo_compute_loss(
                ref_logps,
                new_logps,
                old_logps,
                sampling_per_token_logps,
                input_ids,
                mask,
                beta,
                advantages,
                **extra_kwargs,
                **sc_kwargs,
            )

            # Return loss.detach() or autograd uses 2x VRAM.
            scaled_loss = loss * scaling
            return scaled_loss, (loss.detach(), completion_length, mean_kl, delta, flat_is_ratio, coef_1)
        pass

        device =_new_logps.device
        # The loss is linear in the correction, so its gradient is taken here and chained in backward.
        sc_grad_inputs = None if _sc_correction is None else torch.empty_like(_sc_correction, dtype = torch.float32)
        accumulated_loss              = torch.zeros(1, device = device)[0]
        accumulated_completion_length = torch.zeros(1, device = device)[0]
        accumulated_mean_kl           = torch.zeros(1, device = device)[0]
        accumulated_delta             = []
        accumulated_flat_is_ratio     = []
        accumulated_coef_1            = []

        def accumulate_chunk(
            new_logps_j,
            old_logps_j,
            ref_logps_j,
            sampling_per_token_logps_j,
            input_ids_j,
            mask_j,
            advantages_j,
            scaling,
            grad_inputs_j,
        ):
            (chunk_grad_input,), (chunk_loss, (unscaled_loss, chunk_completion_length, chunk_mean_kl, chunk_delta, chunk_flat_is_ratio, chunk_coef_1)) = torch.func.grad_and_value(
                compute_loss,
                argnums = (0,),
                has_aux = True,
            )(new_logps_j, old_logps_j, ref_logps_j, sampling_per_token_logps_j, input_ids_j, mask_j, advantages_j, scaling)
            accumulated_loss             .add_(unscaled_loss)
            accumulated_completion_length.add_(chunk_completion_length)
            accumulated_mean_kl          .add_(chunk_mean_kl)
            accumulated_delta            .append(chunk_delta)
            accumulated_flat_is_ratio    .append(chunk_flat_is_ratio)
            accumulated_coef_1           .append(chunk_coef_1)
            grad_inputs_j[:] = chunk_grad_input
        pass

        def accumulate_chunk_sc(
            new_logps_j,
            old_logps_j,
            ref_logps_j,
            sampling_per_token_logps_j,
            input_ids_j,
            mask_j,
            advantages_j,
            scaling,
            grad_inputs_j,
            sc_correction_j,
            sc_grad_inputs_j,
        ):
            (chunk_grad_input, chunk_sc_grad), (chunk_loss, (unscaled_loss, chunk_completion_length, chunk_mean_kl, chunk_delta, chunk_flat_is_ratio, chunk_coef_1)) = torch.func.grad_and_value(
                compute_loss,
                argnums = (0, 8),
                has_aux = True,
            )(new_logps_j, old_logps_j, ref_logps_j, sampling_per_token_logps_j, input_ids_j, mask_j, advantages_j, scaling, sc_correction_j)
            accumulated_loss             .add_(unscaled_loss)
            accumulated_completion_length.add_(chunk_completion_length)
            accumulated_mean_kl          .add_(chunk_mean_kl)
            accumulated_delta            .append(chunk_delta)
            accumulated_flat_is_ratio    .append(chunk_flat_is_ratio)
            accumulated_coef_1           .append(chunk_coef_1)
            grad_inputs_j[:] = chunk_grad_input
            sc_grad_inputs_j[:] = chunk_sc_grad
        pass

        from unsloth_zoo.temporary_patches.utils import torch_compile_with_fallback
        accumulate_chunk = torch_compile_with_fallback(
            fullgraph = True,
            # [TODO] Dynamic marking causes torch.compile errors if sequence length is long
            dynamic = True,
            options = torch_compile_options,
        )(accumulate_chunk if _sc_correction is None else accumulate_chunk_sc)

        # Dynamo recompiles when a column slice's storage offset changes; contiguous() resets it to 0.
        _new_logps, _input_ids, _mask, _advantages = (
            x.contiguous() for x in (_new_logps, _input_ids, _mask, _advantages)
        )
        _old_logps, _ref_logps, _sampling_per_token_logps = (
            None if x is None else x.contiguous() for x in (_old_logps, _ref_logps, _sampling_per_token_logps)
        )
        grad_inputs = torch.empty_like(_new_logps)
        grad_inputs_chunks = torch.chunk(grad_inputs,        chunks = n_chunks, dim = 0)
        new_logps  = torch.chunk(_new_logps, chunks = n_chunks, dim = 0)
        if _old_logps is not None:
            old_logps  = torch.chunk(_old_logps, chunks = n_chunks, dim = 0)
        else:
            old_logps = [None] * n_chunks
        if _ref_logps is not None:
            ref_logps  = torch.chunk(_ref_logps, chunks = n_chunks, dim = 0)
        else:
            ref_logps = [None] * n_chunks
        if _sampling_per_token_logps is not None:
            sampling_per_token_logps  = torch.chunk(_sampling_per_token_logps, chunks = n_chunks, dim = 0)
        else:
            sampling_per_token_logps = [None] * n_chunks
        input_ids          = torch.chunk(_input_ids,         chunks = n_chunks, dim = 0)
        mask               = torch.chunk(_mask,              chunks = n_chunks, dim = 0)
        advantages         = torch.chunk(_advantages,        chunks = n_chunks, dim = 0)
        if _sc_correction is not None:
            sc_correction  = torch.chunk(_sc_correction.detach().to(torch.float32), chunks = n_chunks, dim = 0)
            sc_grad_chunks = torch.chunk(sc_grad_inputs,     chunks = n_chunks, dim = 0)

        scaling = scaler.get_scale() if scaler is not None else 1.0
        # A float scale is a dynamo guard (recompile per change); a float32 0-dim tensor is not.
        if scaler is not None and not torch.is_tensor(scaling):
            scaling = torch.full((), float(scaling), dtype = torch.float32, device = device)

        for _chunk_index, (grad_inputs_j, new_logps_j, old_logps_j, ref_logps_j, sampling_per_token_logps_j, input_ids_j, mask_j, advantages_j, ) in \
            enumerate(zip(grad_inputs_chunks, new_logps, old_logps, ref_logps, sampling_per_token_logps, input_ids, mask, advantages)):
            if _sc_correction is not None:
                accumulate_chunk(
                    new_logps_j, old_logps_j, ref_logps_j, sampling_per_token_logps_j, input_ids_j, mask_j,
                    advantages_j, scaling, grad_inputs_j, sc_correction[_chunk_index], sc_grad_chunks[_chunk_index],
                )
                continue

            accumulate_chunk(
                new_logps_j,
                old_logps_j,
                ref_logps_j,
                sampling_per_token_logps_j,
                input_ids_j,
                mask_j,
                advantages_j,
                scaling,
                grad_inputs_j,
            )
        pass

        grad_inputs                  .div_(n_chunks)
        if sc_grad_inputs is not None:
            sc_grad_inputs.div_(n_chunks)
        accumulated_loss             .div_(n_chunks)
        accumulated_completion_length.div_(n_chunks)
        accumulated_mean_kl          .div_(n_chunks)

        if _sampling_per_token_logps is not None:
            accumulated_delta = torch.cat(accumulated_delta, dim=0)
            accumulated_flat_is_ratio = torch.cat(accumulated_flat_is_ratio, dim=0)
        else:
            accumulated_delta = None
            accumulated_flat_is_ratio = None
        accumulated_coef_1  = torch.cat(accumulated_coef_1, dim=0)
        ctx.save_for_backward(grad_inputs)
        ctx.sc_grad_inputs = sc_grad_inputs
        ctx.upstream_scale = upstream_scale
        return (
            accumulated_loss,
            accumulated_completion_length,
            accumulated_mean_kl,
            accumulated_delta,
            accumulated_flat_is_ratio,
            accumulated_coef_1
        )
    pass

    @staticmethod
    def backward(ctx, grad_output, dcompletion_length, dmean_kl, ddelta, ddflat_is_ratio, dcoef_1):
        (grad_input,) = ctx.saved_tensors
        sc_grad_input = getattr(ctx, "sc_grad_inputs", None)
        if ctx.upstream_scale is not None:
            grad_input = grad_input * (grad_output * ctx.upstream_scale)
            if sc_grad_input is not None:
                sc_grad_input = sc_grad_input * (grad_output * ctx.upstream_scale)
        return (grad_input, None, None, None, None, None, None, None, None, None, None, None, None, sc_grad_input)
pass
RL_REPLACEMENTS["UnslothEfficientGRPO"] = UnslothEfficientGRPO


class UnslothGRPOEntropyBonus(torch.autograd.Function):
    """Scales the gradient as UnslothEfficientGRPO does: grad_output is ignored unless upstream_scale is set."""
    @staticmethod
    def forward(ctx, entropies, weights, scaling, upstream_scale = None):
        ctx.save_for_backward(weights)
        ctx.scaling = scaling
        ctx.upstream_scale = upstream_scale
        return (entropies.to(torch.float32) * weights).sum()

    @staticmethod
    def backward(ctx, grad_output):
        (weights,) = ctx.saved_tensors
        grad = weights * ctx.scaling
        if ctx.upstream_scale is not None:
            grad = grad * (grad_output * ctx.upstream_scale)
        return grad, None, None, None
pass
RL_REPLACEMENTS["UnslothGRPOEntropyBonus"] = UnslothGRPOEntropyBonus


_FP32_MIN = torch.finfo(torch.float32).min


def _raw_entropy_rows(flat, temperature, clamp):
    # Slices bound the fp32 copies; clamp makes a -inf logit contribute 0, not 0 * -inf = NaN.
    out = torch.empty(flat.shape[0], dtype = torch.float32, device = flat.device)
    step = max(1, (1 << 26) // max(int(flat.shape[-1]), 1))
    for lo in range(0, flat.shape[0], step):
        log_p = torch.log_softmax(flat[lo : lo + step].to(torch.float32) / temperature, dim = -1)
        if clamp:
            log_p.clamp_(min = _FP32_MIN)
        out[lo : lo + step] = -(log_p.exp() * log_p).sum(-1)
        del log_p
    return out
pass


def grpo_raw_entropy_rows(flat, temperature):
    """Entropy per row of softmax(flat / temperature), redone with the clamp on NaN; compiled code always clamps."""
    if torch.compiler.is_compiling():
        return _raw_entropy_rows(flat, temperature, True), True
    out = _raw_entropy_rows(flat, temperature, False)
    if bool(torch.isnan(out).any()):
        return _raw_entropy_rows(flat, temperature, True), True
    return out, False
pass


class _RawLogitsEntropy(torch.autograd.Function):
    """Per-row entropy; backward recomputes the softmax instead of saving it."""

    @staticmethod
    def forward(ctx, logits, temperature):
        V = logits.shape[-1]
        out, ctx.clamp = grpo_raw_entropy_rows(logits.reshape(-1, V), temperature)
        ctx.save_for_backward(logits, out)
        ctx.temperature = temperature
        return out.reshape(logits.shape[:-1])

    @staticmethod
    def backward(ctx, grad_output):
        logits, out = ctx.saved_tensors
        temperature = ctx.temperature
        V = logits.shape[-1]
        flat = logits.reshape(-1, V)
        grad = grad_output.reshape(-1).to(torch.float32)
        grad_logits = torch.empty_like(flat)
        step = max(1, (1 << 26) // max(int(V), 1))
        for lo in range(0, flat.shape[0], step):
            log_p = torch.log_softmax(flat[lo : lo + step].to(torch.float32) / temperature, dim = -1)
            if ctx.clamp:
                log_p.clamp_(min = _FP32_MIN)
            scale = (grad[lo : lo + step] / -temperature).unsqueeze(-1)
            entropy = out[lo : lo + step].unsqueeze(-1)
            if torch.is_grad_enabled():
                # create_graph: out of place, so autograd can differentiate through the backward.
                chunk_grad = log_p.exp() * (log_p + entropy) * scale
            else:
                # First order: reuse the private log_softmax tile, so the slice needs two fp32 tiles, not four.
                chunk_grad = log_p.exp().mul_(log_p.add_(entropy)).mul_(scale)
            grad_logits[lo : lo + step] = chunk_grad
            del log_p, chunk_grad
        return grad_logits.reshape(logits.shape), None
pass


def grpo_raw_logits_entropy(logits, temperature):
    return _RawLogitsEntropy.apply(logits, float(temperature))
pass


def grpo_entropy_bonus_weights(completion_mask, entropy_mask, entropy_coef, loss_kwargs, trl_version = None, training = True):
    """Per-token weights w with sum(w * entropies) == -entropy_coef * TRL's entropy_loss."""
    weights = completion_mask.to(torch.float32)
    if entropy_mask is not None:
        weights = weights * entropy_mask
    sample_weight = loss_kwargs.get("sample_weight", None)
    if sample_weight is not None:
        # Zero-variance exclusion drops a completion from the whole loss, the entropy bonus included.
        weights = weights * (sample_weight.to(weights.device) > 0).to(weights.dtype).unsqueeze(-1)
    if trl_version is None:
        try:
            import trl
            trl_version = trl.__version__
        except Exception:
            trl_version = "0"
    from packaging.version import Version
    loss_type = loss_kwargs.get("loss_type", "grpo")
    if Version(trl_version) < Version("1.10.0") and loss_type in ("cispo", "dapo", "vespo"):
        # TRL >= 1.9.1 (trl#6024) rescales to one accumulation window; steps_per_generation is None in eval.
        window = 1.0
        spg = loss_kwargs.get("steps_per_generation", None)
        if spg and Version(trl_version) >= Version("1.9.1"):
            window = loss_kwargs.get("current_gradient_accumulation_steps", 1) / spg
        if sample_weight is not None:
            # sample_weight is 1 / kept tokens of the generation batch, so excluded rows do not dilute the bonus.
            normalizer = window / loss_kwargs.get("num_processes", 1)
            row_weight = sample_weight.to(device = weights.device, dtype = weights.dtype).unsqueeze(-1)
            return weights * row_weight * (-entropy_coef / normalizer)
        num_items_in_batch = loss_kwargs.get("num_items_in_batch", None)
        if torch.is_tensor(num_items_in_batch):
            normalizer = num_items_in_batch.clamp(min = 1.0) / loss_kwargs.get("num_processes", 1)
        else:
            normalizer = max(float(num_items_in_batch), 1.0) / loss_kwargs.get("num_processes", 1)
        return weights * (-entropy_coef / (normalizer * window))
    # Unsloth before #11337 passes the training window's accumulation steps into eval too.
    accumulation_steps = loss_kwargs.get("current_gradient_accumulation_steps", 1) if training else 1
    return weights * (-entropy_coef / weights.sum().clamp(min = 1.0) / accumulation_steps)
pass
RL_REPLACEMENTS["grpo_entropy_bonus_weights"] = grpo_entropy_bonus_weights


def grpo_adaptive_entropy_coef(trainer):
    """The coefficient is fixed for the accumulation window; before any measurement (inf) the bonus is off."""
    last = getattr(trainer, "_last_world_entropy", float("inf"))
    target = getattr(trainer.args, "entropy_target", 0.0)
    return float(getattr(trainer, "entropy_coef", 0.0) or 0.0) if last <= target else 0.0
pass
RL_REPLACEMENTS["grpo_adaptive_entropy_coef"] = grpo_adaptive_entropy_coef


def grpo_adaptive_entropy_update(trainer, entropies, mask, sample_weight = None):
    """As TRL >= 1.8: entropy_coef moves only at the optimizer-step boundary, from the entropy over all ranks."""
    args = trainer.args
    with torch.no_grad():
        m = mask.to(device = entropies.device, dtype = torch.float32)
        if sample_weight is not None:
            # Match the entropy bonus: excluded rows do not set the next coefficient, kept tokens count equally.
            m = m * (sample_weight.to(m.device) > 0).unsqueeze(-1)
        stats = torch.stack([(entropies.detach().to(torch.float32) * m).sum(), m.sum()])
        window = getattr(trainer, "_entropy_window_stats", None)
        trainer._entropy_window_stats = stats if window is None else window + stats
        accelerator = trainer.accelerator
        if not getattr(accelerator, "sync_gradients", True):
            return
        totals = accelerator.reduce(trainer._entropy_window_stats, reduction = "sum")
        world_entropy = (totals[0] / totals[1].clamp(min = 1.0)).item()
        coef = float(getattr(trainer, "entropy_coef", 0.0) or 0.0)
        if world_entropy <= args.entropy_target:
            coef = min(coef + args.entropy_coef_delta, args.entropy_coef_max)
        else:
            coef = max(coef - args.entropy_coef_delta, args.entropy_coef_min)
        trainer.entropy_coef = coef
        trainer._last_world_entropy = world_entropy
        trainer._entropy_window_stats = None
        metrics = getattr(trainer, "_metrics", None)
        if isinstance(metrics, dict) and "train" in metrics:
            metrics["train"]["entropy_coef"].append(coef)
pass
RL_REPLACEMENTS["grpo_adaptive_entropy_update"] = grpo_adaptive_entropy_update


_HIGH_ENTROPY_MASK_PADS = {}
def _high_entropy_mask_pads(method):
    # TRL 0.22 and 0.23 gather unpadded tokens and return early on a rank that has none.
    func = getattr(method, "__func__", method)
    pads = _HIGH_ENTROPY_MASK_PADS.get(func, None)
    if pads is None:
        try:
            source = inspect.getsource(func)
            pads = ("pad_across_processes" in source) or ("accelerator.gather" not in source)
        except Exception:
            pads = True
        _HIGH_ENTROPY_MASK_PADS[func] = pads
    return pads
pass


def grpo_high_entropy_mask(trainer, entropies, mask, threshold, sample_weight = None):
    """Pads the gather for TRL < 0.24 on several processes, where a rank with no valid tokens would hang training."""
    if sample_weight is not None:
        mask = mask * (sample_weight.to(mask.device) > 0).to(mask.dtype).unsqueeze(-1)
    accelerator = getattr(trainer, "accelerator", None)
    if getattr(accelerator, "num_processes", 1) > 1 and not _high_entropy_mask_pads(trainer.get_high_entropy_mask):
        local = entropies[mask.bool()].float()
        # entropies are >= 0, so a negative sentinel cannot collide with a real value
        pad_value = -1e9
        padded = accelerator.pad_across_processes(local, dim = 0, pad_index = pad_value)
        gathered = accelerator.gather(padded)
        gathered = gathered[gathered != pad_value]
        if gathered.numel() == 0:
            return torch.zeros_like(entropies, dtype = torch.bool)
        entropy_threshold = torch.quantile(gathered, threshold)
        entropy_mask = (entropies * mask.float()) >= entropy_threshold
        return entropy_mask & mask.bool()
    return trainer.get_high_entropy_mask(entropies, mask, threshold)
pass


def grpo_trainer_setting(trainer, name, default = None):
    """TRL's trainer keeps these settings from __init__: `args` can already hold the ones of the next trial."""
    holder = trainer if hasattr(trainer, name) else getattr(trainer, "args", None)
    return getattr(holder, name, default)
pass
RL_REPLACEMENTS["grpo_trainer_setting"] = grpo_trainer_setting


def _warn_unsupported_grpo_options(trainer):
    """Warn once per trainer about GRPOConfig options this path ignores."""
    if getattr(trainer, "_unsloth_grpo_unsupported_warned", False):
        return
    args = getattr(trainer, "args", None)

    unsupported = []
    top_entropy_quantile = grpo_trainer_setting(trainer, "top_entropy_quantile", 1.0)
    if top_entropy_quantile is not None and top_entropy_quantile < 1.0 and not hasattr(trainer, "get_high_entropy_mask"):
        unsupported.append(f"top_entropy_quantile={top_entropy_quantile}")
    if grpo_trainer_setting(trainer, "use_adaptive_entropy", False) and not hasattr(args, "entropy_target"):
        unsupported.append("use_adaptive_entropy=True (this TRL has no entropy_target)")
    # These only act on vLLM sampling logprobs, which need vllm_importance_sampling_correction.
    if not (getattr(trainer, "use_vllm", False) and getattr(trainer, "vllm_importance_sampling_correction", False)):
        _names = ("UNSLOTH_GRPO_VLLM_IS_MODE", "UNSLOTH_GRPO_VLLM_IS_CLIP", "UNSLOTH_GRPO_ROLLOUT_RS", "UNSLOTH_GRPO_ROLLOUT_METRICS")
        if os.environ.get("UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD", "0") == "1":
            # Rejection and the mismatch metrics run on pi_theta / pi_rollout there (verl bypass mode).
            _names = _names[:2]
        for name in _names:
            if os.environ.get(name, "") not in ("", "0"):
                unsupported.append(f"{name}={os.environ[name]} (needs use_vllm and vllm_importance_sampling_correction=True)")

    if unsupported:
        message = (
            "Unsloth: GRPOConfig option(s) " + ", ".join(unsupported) + " are set but "
            "are not supported by Unsloth's optimized GRPO path and will be ignored "
            "(training proceeds as standard GRPO)."
        )
        try:
            logger.warning(message)
        except Exception:
            import warnings as _warnings
            _warnings.warn(message)
        # Only latch after warning, so a config changed mid-run still gets one warning.
        try:
            trainer._unsloth_grpo_unsupported_warned = True
        except Exception:
            pass
    return
pass
RL_REPLACEMENTS["_warn_unsupported_grpo_options"] = _warn_unsupported_grpo_options


def _grpo_vllm_sampling_params_reach_generation(trainer):
    """TRL >= 0.28: Unsloth's generate wrapper reroutes vllm_sampling_params only for a weight-sharing engine."""
    vllm_generation = getattr(trainer, "vllm_generation", None)
    if getattr(vllm_generation, "mode", grpo_trainer_setting(trainer, "vllm_mode")) == "server":
        return False
    if vllm_generation is None:
        return True
    generate = getattr(type(vllm_generation), "generate", None)
    if not getattr(generate, "_unsloth_vllm_generation_lora_wrapped", False):
        return False
    llm = getattr(vllm_generation, "llm", None)
    if llm is None:
        return False
    return bool(getattr(llm, "shared_weights", False) or getattr(vllm_generation, "unsloth_fast_inference_lora", False))
pass


def _grpo_rollout_setting(trainer, name):
    """TRL >= 0.28 samples with VLLMGeneration's copies, which a later edit of the trainer does not reach."""
    kept = name.removeprefix("vllm_")
    for holder in (getattr(trainer, "vllm_generation", None), trainer):
        if hasattr(holder, kept):
            return getattr(holder, kept)
    return grpo_trainer_setting(trainer, name)
pass


def _grpo_rollout_generation_kwargs(trainer):
    asked = getattr(getattr(trainer, "args", None), "generation_kwargs", None)
    generation = getattr(trainer, "vllm_generation", None)
    kept = getattr(generation, "generation_kwargs", None)
    if not isinstance(kept, dict):
        return asked
    bias = kept.get("logit_bias", None)
    image_token = getattr(getattr(getattr(generation, "model", None), "config", None), "image_token_id", None)
    if isinstance(bias, dict) and image_token in bias and all(value == -100 for value in bias.values()) \
            and not (isinstance(asked, dict) and asked.get("logit_bias", None) == bias):
        # TRL's own ban on image tokens, not a setting of the user.
        return {**kept, "logit_bias": None}
    return kept
pass


def _grpo_rollout_sampling_params(trainer, keys):
    """Later sources override earlier ones, as they do for the SamplingParams."""
    params = {key: _grpo_rollout_setting(trainer, key) for key in keys}
    vllm_sampling_params = getattr(
        getattr(trainer, "vllm_generation", None), "_unsloth_vllm_sampling_params",
        getattr(getattr(trainer, "args", None), "vllm_sampling_params", None),
    )
    if vllm_sampling_params is not None and not _grpo_vllm_sampling_params_reach_generation(trainer):
        vllm_sampling_params = None
    vllm_overrides = getattr(vllm_sampling_params, "_set_kwargs", None)
    if vllm_overrides is None and vllm_sampling_params is not None:
        # Use the trainer module's own grpo_update_SamplingParams: which fields it copies depends on the version.
        update = grpo_update_SamplingParams
        for klass in type(trainer).__mro__:
            candidate = getattr(sys.modules.get(klass.__module__, None), "grpo_update_SamplingParams", None)
            if callable(candidate):
                update = candidate
                break
        try:
            vllm_overrides = update(type(vllm_sampling_params), {}, vllm_sampling_params)
        except Exception:
            vllm_overrides = grpo_update_SamplingParams(type(vllm_sampling_params), {}, vllm_sampling_params)
    for overrides in (
        _grpo_rollout_generation_kwargs(trainer),
        vllm_overrides,
    ):
        if isinstance(overrides, dict):
            for key in params:
                if overrides.get(key, None) is not None:
                    params[key] = overrides[key]
    return params
pass


# vLLM v1 applies these to the logits before truncation, so the trainer never sees the resulting logits.
_PRE_TRUNCATION_NEUTRAL = {
    "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0, "min_tokens": 0,
}
_PRE_TRUNCATION_OPTIONAL = (
    "logit_bias", "bad_words", "allowed_token_ids", "logits_processors",
    "structured_outputs", "guided_decoding", "vllm_structured_outputs_regex", "vllm_guided_decoding_regex",
)


_UNREPLAYED_PENALTY_NEUTRAL = {"repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}


def grpo_warn_unreplayed_penalties(trainer):
    """vLLM applies penalties before recording logprobs; the trainer never replays them, which skews the IS ratio."""
    if getattr(trainer, "_unsloth_grpo_penalty_warned", False):
        return
    try:
        trainer._unsloth_grpo_penalty_warned = True
    except Exception:
        pass
    if not (getattr(trainer, "use_vllm", False) and getattr(trainer, "vllm_importance_sampling_correction", False)):
        return
    params = _grpo_rollout_sampling_params(trainer, tuple(_UNREPLAYED_PENALTY_NEUTRAL) + ("logit_bias",))
    found = []
    for key, neutral in _UNREPLAYED_PENALTY_NEUTRAL.items():
        value = params[key]
        try:
            if value is not None and float(value) != neutral:
                found.append(f"{key}={value}")
        except (TypeError, ValueError):
            found.append(f"{key}={value!r}")
    if params["logit_bias"]:
        found.append("logit_bias")
    if not found:
        return
    message = (
        "Unsloth: GRPO rollouts use " + ", ".join(found) + " with vllm_importance_sampling_correction on. "
        "vLLM applies these before it records the sampling logprobs and the trainer does not replay them, so "
        "the importance ratio also corrects for the penalty itself, not only for the train / rollout numerics."
    )
    try:
        logger.warning(message)
    except Exception:
        import warnings as _warnings
        _warnings.warn(message)
pass
RL_REPLACEMENTS["grpo_warn_unreplayed_penalties"] = grpo_warn_unreplayed_penalties


def _grpo_rollout_kv_cache_is_fp8(trainer):
    """Whether the engine generating the rollouts stores its KV cache in FP8."""
    llm = getattr(trainer, "llm", None)
    if llm is None:
        llm = getattr(getattr(trainer, "vllm_generation", None), "llm", None)
    if llm is None:
        llm = getattr(getattr(trainer, "model", None), "vllm_engine", None)
    if llm is None:
        return False
    if getattr(llm, "_unsloth_float8_kv_cache", False):
        return True
    config = getattr(getattr(llm, "llm_engine", None), "vllm_config", None)
    dtype = getattr(getattr(config, "cache_config", None), "cache_dtype", None)
    return isinstance(dtype, str) and dtype.startswith("fp8")
pass


def grpo_warn_fp8_kv_cache_without_is(trainer):
    if getattr(trainer, "_unsloth_grpo_fp8_kv_warned", False):
        return
    try:
        trainer._unsloth_grpo_fp8_kv_warned = True
    except Exception:
        pass
    if not getattr(trainer, "use_vllm", False) or getattr(trainer, "vllm_importance_sampling_correction", False):
        return
    if not _grpo_rollout_kv_cache_is_fp8(trainer):
        return
    message = (
        "Unsloth: GRPO rollouts use an FP8 KV cache (float8_kv_cache = True) with "
        "vllm_importance_sampling_correction off. An FP8 KV cache about doubles the train / rollout "
        "logprob mismatch (verl: k3 0.00264 -> 0.00534); set vllm_importance_sampling_correction = True "
        "to correct for it, or load without float8_kv_cache."
    )
    try:
        logger.warning(message)
    except Exception:
        import warnings as _warnings
        _warnings.warn(message)
pass
RL_REPLACEMENTS["grpo_warn_fp8_kv_cache_without_is"] = grpo_warn_fp8_kv_cache_without_is


def grpo_truncated_support_blockers(trainer):
    """Rollout settings under which the recomputed kept set cannot match vLLM's."""
    params = _grpo_rollout_sampling_params(
        trainer, ("temperature",) + tuple(_PRE_TRUNCATION_NEUTRAL) + _PRE_TRUNCATION_OPTIONAL,
    )
    blockers = []
    for key, neutral in _PRE_TRUNCATION_NEUTRAL.items():
        if params[key] is not None and float(params[key]) != neutral:
            blockers.append(f"{key}={params[key]}")
    for key in _PRE_TRUNCATION_OPTIONAL:
        value = params[key]
        if value is not None and not (isinstance(value, (dict, list, tuple, set, str)) and len(value) == 0):
            blockers.append(key)
    # The loss scales by the trainer's temperature; vLLM truncates at the rollout's.
    trainer_temperature = getattr(trainer, "temperature", None)
    if trainer_temperature is None:
        trainer_temperature = getattr(getattr(trainer, "args", None), "temperature", None)
    rollout_temperature = params["temperature"]
    if rollout_temperature is not None and trainer_temperature is not None \
            and float(rollout_temperature) != float(trainer_temperature):
        blockers.append(f"rollout temperature={rollout_temperature} != trainer temperature={trainer_temperature}")
    return blockers
pass


def grpo_sampling_support(trainer):
    """(top_k, top_p, min_p) the rollouts were truncated with, or None for full-vocabulary sampling."""
    params = _grpo_rollout_sampling_params(trainer, ("top_k", "top_p", "min_p"))
    # top_k None / 0 / -1 all mean no top-k in TRL and vLLM.
    top_k = max(int(params["top_k"] or 0), 0)
    top_p = 1.0 if params["top_p"] is None else float(params["top_p"])
    min_p = 0.0 if params["min_p"] is None else float(params["min_p"])
    if top_k == 0 and top_p >= 1.0 and min_p <= 0.0:
        return None
    return top_k, top_p, min_p
pass


def grpo_truncated_support_setting():
    """"on" always scores over the kept set, "off" never does, "default" lets the automatic check decide."""
    value = os.environ.get("UNSLOTH_GRPO_TRUNCATED_SUPPORT", "").strip().lower()
    if value in ("1", "true", "yes", "on"): return "on"
    if value in ("0", "false", "no", "off"): return "off"
    return "default"
pass


def grpo_truncated_support_kwargs(trainer):
    """support_* kwargs to score over the vLLM rollouts' top_k / top_p / min_p kept set, else {}.
    =1 always, =0 never, unset when grpo_truncated_support_automatic (as TRL >= 1.17). Full-vocabulary
    scoring biases each IS ratio low by the kept mass (~0.97/token at min_p = 0.1). Otherwise full
    vocabulary (verl, TRL < 1.17), warning once if truncated logprobs reach the IS correction / off-policy mask."""
    if not getattr(trainer, "use_vllm", False):
        return {}
    support = grpo_sampling_support(trainer)
    excluded = _grpo_engine_excluded_ids(trainer)
    if excluded is not None and (support is None or grpo_rollout_logprobs_untruncated(trainer)) \
            and _grpo_excluded_only_placeholders(trainer):
        # Placeholder ids alone keep the fused full-vocabulary scorer; their mass is in the IS ratio.
        excluded = None
    if support is None and excluded is None:
        return {}
    if grpo_rollout_logprobs_untruncated(trainer):
        # Full vocabulary minus rows vLLM always biases to -inf.
        if excluded is None:
            return {}
        return {"support_top_k": 0, "support_top_p": 1.0, "support_min_p": 0.0, "support_excluded_ids": excluded}
    top_k, top_p, min_p = support if support is not None else (0, 1.0, 0.0)
    setting = grpo_truncated_support_setting()
    automatic = setting == "default" and grpo_truncated_support_automatic(trainer, support)
    if setting != "on" and not automatic:
        consumed = (
            getattr(trainer, "vllm_importance_sampling_correction", False)
            or grpo_trainer_setting(trainer, "off_policy_mask_threshold") is not None
        )
        if setting != "off" and consumed and not getattr(trainer, "_unsloth_truncated_support_warned", False):
            truncation = (
                f"top_k={top_k}, top_p={top_p}, min_p={min_p}" if support is not None else ""
            )
            if excluded is not None:
                truncation += (" and " if truncation else "") + (
                    f"{excluded.numel()} padded vocabulary rows suppressed"
                )
            logger.warning(
                f"Unsloth: rollouts sample with {truncation}, so "
                "vLLM's logprobs are renormalised over the kept tokens while the trainer scores the "
                "full vocabulary (Unsloth scores the kept set by itself only when these logprobs feed the "
                "IS correction from a colocated engine returning processed logprobs on NVIDIA CUDA, as TRL "
                ">= 1.17 does). The importance sampling ratio / off-policy mask then sees a "
                "systematic gap of log(kept probability mass) per token. Set "
                "UNSLOTH_GRPO_TRUNCATED_SUPPORT=1 to score the trainer over the same kept set (this also "
                "trains the kept-set renormalised policy, whose gradient is zero where one token is kept), "
                "or =0 to silence this."
            )
            trainer._unsloth_truncated_support_warned = True
        return {}
    blockers = grpo_truncated_support_blockers(trainer)
    if blockers:
        if not getattr(trainer, "_unsloth_truncated_support_blocked_warned", False):
            logger.warning(
                ("Unsloth: ignoring UNSLOTH_GRPO_TRUNCATED_SUPPORT=1 because the rollouts use "
                 if setting == "on" else
                 "Unsloth: not scoring the trainer over the rollouts' top_k / top_p / min_p kept set "
                 "(automatic for truncated vLLM rollouts feeding the IS correction; "
                 "UNSLOTH_GRPO_TRUNCATED_SUPPORT=0 silences this) because the rollouts use ")
                + f"{', '.join(blockers)}, which vLLM applies before truncating, so the trainer cannot "
                "rebuild the same kept set. Scoring over the full vocabulary instead."
            )
            trainer._unsloth_truncated_support_blocked_warned = True
        return {}
    kwargs = {"support_top_k": top_k, "support_top_p": top_p, "support_min_p": min_p}
    if automatic and not getattr(trainer, "_unsloth_truncated_support_auto_noted", False):
        logger.warning(
            f"Unsloth: rollouts sample with top_k={top_k}, top_p={top_p}, min_p={min_p} and feed the "
            "IS correction, so the trainer scores the same kept set as vLLM (the kept set is rebuilt "
            "from the trainer's logits, so a token at the cutoff can differ from the sampler's). "
            "UNSLOTH_GRPO_TRUNCATED_SUPPORT=0 scores the full vocabulary instead, =1 always scores the kept set."
        )
        trainer._unsloth_truncated_support_auto_noted = True
    if grpo_vllm_sampler_uses_triton(trainer, top_k, top_p):
        kwargs["support_triton_sampler"] = True
    if excluded is not None:
        kwargs["support_excluded_ids"] = excluded
    return kwargs
pass
RL_REPLACEMENTS["grpo_truncated_support_kwargs"] = grpo_truncated_support_kwargs
# Counts GRPO loss calls that scored the current policy over the kept set.
_GRPO_TRUNCATED_SUPPORT_STATS = {"on": 0}


def grpo_rollout_logprobs_untruncated(trainer):
    """True when the colocated vLLM engine returns logprobs from before min_p / top_k / top_p."""
    if not getattr(trainer, "_unsloth_vllm_untruncated_logprobs", False):
        return False
    try:
        from unsloth_zoo.vllm_utils import UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS as state
    except Exception:
        return False
    return bool(state.get("on")) and bool(state.get("installed"))
pass


def grpo_truncated_support_automatic(trainer, support = None):
    """Needs an engine known to return processed logprobs: raw or unknown ones would bias the IS ratio."""
    if not getattr(trainer, "use_vllm", False):
        return False
    if grpo_rollout_logprobs_untruncated(trainer):
        return False
    if support is None:
        support = grpo_sampling_support(trainer)
    if support is None:
        return False
    if not getattr(trainer, "vllm_importance_sampling_correction", False):
        return False
    temperature = _grpo_rollout_sampling_params(trainer, ("temperature",))["temperature"]
    if temperature is not None and float(temperature) <= 0.0:
        return False
    if not _grpo_truncated_support_auto_platform():
        return False
    return _grpo_rollout_logprobs_processed(trainer) is True
pass


def _grpo_truncated_support_auto_platform():
    # is_rocm_torch: ROCm SDK wheels leave torch.version.hip unset.
    from unsloth_zoo.rocm_build import is_rocm_torch
    return not is_rocm_torch(torch) and torch.cuda.is_available()
pass


def _grpo_rollout_logprobs_processed(trainer):
    """Whether the colocated engine's logprobs_mode is processed_*; None if unknown (e.g. server mode)."""
    llm = getattr(trainer, "llm", None)
    if llm is None:
        llm = getattr(getattr(trainer, "vllm_generation", None), "llm", None)
    engine = getattr(llm, "llm_engine", None) if llm is not None else None
    for config in (
        getattr(engine, "model_config", None),
        getattr(getattr(engine, "vllm_config", None), "model_config", None),
    ):
        mode = getattr(config, "logprobs_mode", None)
        if mode is not None:
            return str(getattr(mode, "value", mode)).startswith("processed")
    return None
pass


def _grpo_rollout_llm(trainer):
    llm = getattr(trainer, "llm", None)
    if llm is None:
        llm = getattr(getattr(trainer, "vllm_generation", None), "llm", None)
    return llm
pass


def _grpo_excluded_only_placeholders(trainer):
    """True when every engine-masked id is a multimodal placeholder."""
    llm = _grpo_rollout_llm(trainer)
    record = getattr(llm, "_unsloth_padded_vocab_bias", None) if llm is not None else None
    placeholders = getattr(llm, "_unsloth_placeholder_ids", None) if llm is not None else None
    if not record or not placeholders:
        return False
    return set(record[0]) <= set(placeholders)
pass


def _grpo_engine_excluded_ids(trainer):
    """Token ids vLLM never samples: Unsloth biases them to -inf, which vLLM applies before truncation."""
    llm = _grpo_rollout_llm(trainer)
    record = getattr(llm, "_unsloth_padded_vocab_bias", None) if llm is not None else None
    if not record:
        return None
    ids, bias = record
    if not ids or bias != float("-inf"):
        return None
    cached = getattr(trainer, "_unsloth_support_excluded_ids", None)
    if cached is not None and cached[0] == tuple(ids):
        return cached[1]
    device = None
    try:
        device = next(trainer.model.parameters()).device
    except Exception:
        pass
    excluded = torch.tensor(list(ids), dtype = torch.long, device = device)
    try:
        trainer._unsloth_support_excluded_ids = (tuple(ids), excluded)
    except Exception:
        pass
    return excluded
pass


def _vllm_sampler_version():
    try:
        from importlib.metadata import version as importlib_version
        from packaging.version import Version
        return Version(importlib_version("vllm"))
    except Exception:
        return None
pass


def _vllm_has_triton():
    try:
        from vllm.triton_utils import HAS_TRITON
        return bool(HAS_TRITON)
    except Exception:
        import importlib.util
        return importlib.util.find_spec("triton") is not None
pass


def grpo_vllm_sampler_uses_triton(trainer, top_k, top_p):
    """Triton and PyTorch vLLM samplers keep different tokens when logits tie at the cutoff."""
    if top_k == 0 and top_p >= 1.0:
        return False
    forced = os.environ.get("UNSLOTH_GRPO_TRUNCATED_SUPPORT_SAMPLER", "auto").strip().lower()
    version = _vllm_sampler_version()
    if forced in ("triton", "pytorch"):
        uses_triton, caveats = forced == "triton", []
    else:
        from packaging.version import Version
        caveats = []
        if version is None:
            uses_triton = False
            caveats.append("vLLM is not installed here, so its sampler is assumed to be the PyTorch one")
        elif version < Version("0.17.0") or not _vllm_has_triton():
            uses_triton = False
        elif version < Version("0.30.0"):
            # vLLM picks the sampler per decode step by row count, which the trainer cannot know: follow PyTorch.
            uses_triton = False
            if top_k > 0:
                caveats.append(
                    f"vLLM {version} masks decode batches of 8 or more sequences with its Triton kernel, "
                    "which keeps exactly top_k of the logits tied at the cutoff (PyTorch keeps them all), "
                    "and fewer than 8 with its PyTorch sampler, so the trainer follows the PyTorch one"
                )
        else:
            uses_triton = True
        args = getattr(trainer, "args", None)
        if getattr(args, "vllm_mode", None) == "server":
            caveats.append(
                "in server mode the serving vLLM may differ from the installed one; set "
                "UNSLOTH_GRPO_TRUNCATED_SUPPORT_SAMPLER=triton or pytorch to match it"
            )
    if uses_triton and top_k > 0 and top_p < 1.0:
        caveats.append(
            "with both top_k and top_p, the Triton kernel's budget for logits tied at the top_p "
            "cutoff is not reproducible"
        )
    if caveats and not getattr(trainer, "_unsloth_truncated_support_sampler_warned", False):
        logger.warning(
            "Unsloth: UNSLOTH_GRPO_TRUNCATED_SUPPORT=1 scores the kept set of vLLM's "
            f"{'Triton' if uses_triton else 'PyTorch'} top-k / top-p sampler, but "
            + "; ".join(caveats)
            + ". Rows whose cutoff falls inside a run of equal logits can then be renormalised "
            "over a slightly different set than the rollout's; all other rows match exactly."
        )
        try:
            trainer._unsloth_truncated_support_sampler_warned = True
        except Exception:
            pass
    return uses_triton
pass


def _grpo_fsdp_module_types():
    types_ = []
    try:
        from torch.distributed.fsdp import FSDPModule
        types_.append(FSDPModule)
    except Exception:
        try:
            from torch.distributed._composable.fsdp import FSDPModule
            types_.append(FSDPModule)
        except Exception:
            pass
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel
        types_.append(FullyShardedDataParallel)
    except Exception:
        pass
    return tuple(types_)
pass


def grpo_forwards_are_collective(model):
    """FSDP (Unsloth's native FSDP2, accelerate's FSDP2 / FSDP1), DeepSpeed ZeRO-3, expert, tensor or context
    parallel: every forward all-gathers (expert parallel all-to-alls per MoE block, tensor parallel all-reduces
    per block, Ulysses context parallel all-to-alls per attention layer), so ranks must run the same number of
    forwards."""
    import torch.distributed as dist
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() == 1:
        return False
    # apply_expert_parallel / apply_tensor_parallel stamp their mesh on every model level, PeftModel included.
    if model.__dict__.get("_unsloth_ep", None) is not None or model.__dict__.get("_unsloth_tp", None) is not None:
        return True
    # Unsloth's DPO / GRPO context parallel scope is live inside compute_loss and the logps passes.
    _cp = sys.modules.get("unsloth.context_parallel", None)
    _get_cp_manager = getattr(_cp, "get_cp_manager", None)
    if _get_cp_manager is not None and _get_cp_manager() is not None:
        return True
    # accelerate shards the root itself (fully_shard / FSDP wrapper), after any cached walk below.
    _fsdp_types = _grpo_fsdp_module_types()
    if _fsdp_types and isinstance(model, _fsdp_types):
        return True
    # ZeRO-3 is read live, not cached: the DeepSpeed config can go live after the first call.
    from unsloth_zoo.temporary_patches.utils import zero3_partitioned_training
    if zero3_partitioned_training():
        return True
    # ds_id survives a cleared DeepSpeed config; ZeRO-3 converts every param, so checking the first is enough.
    if model.__dict__.get("_unsloth_grpo_zero3_partitioned", False):
        return True
    if "deepspeed.runtime.zero.partition_parameters" in sys.modules and hasattr(
        next(iter(model.parameters()), None), "ds_id"
    ):
        model.__dict__["_unsloth_grpo_zero3_partitioned"] = True
        return True
    cached = model.__dict__.get("_unsloth_grpo_collective_forwards", None)
    if cached is None:
        cached = any(
            module.__dict__.get("_unsloth_reshard_after_forward", False) not in (False, None, 0)
            # Expert / tensor parallel under a wrapper that is not a model level (a DDP module).
            or module.__dict__.get("_unsloth_ep", None) is not None
            or module.__dict__.get("_unsloth_tp", None) is not None
            # Decoders Unsloth's DPO / GRPO context parallel hooked.
            or module.__dict__.get("_unsloth_cp_rl_manager", None) is not None
            or (bool(_fsdp_types) and isinstance(module, _fsdp_types))
            for module in model.modules()
        )
        model.__dict__["_unsloth_grpo_collective_forwards"] = cached
    return cached
pass


def grpo_agree_mini_batch(B, device):
    import torch.distributed as dist
    value = torch.tensor([int(B)], dtype = torch.int64, device = device)
    dist.all_reduce(value, op = dist.ReduceOp.MAX)
    return int(value.item())
pass


_n_chunks_deprecation_warned = False

def _warn_deprecated_n_chunks(n_chunks):
    """Unsloth's generated trainer still passes unsloth_num_chunks, but its value is ignored."""
    global _n_chunks_deprecation_warned
    if _n_chunks_deprecation_warned:
        return
    if n_chunks is None or n_chunks == -1 or n_chunks == 1:
        return
    _n_chunks_deprecation_warned = True
    message = (
        "Unsloth: unsloth_num_chunks is deprecated and is ignored; the GRPO loss now "
        "always runs as a single chunk, since memory is managed by "
        "unsloth_grpo_mini_batch and unsloth_logit_chunk_multiplier."
    )
    try:
        logger.warning(message)
    except Exception:
        import warnings as _warnings
        _warnings.warn(message)
    return
pass
RL_REPLACEMENTS["_warn_deprecated_n_chunks"] = _warn_deprecated_n_chunks


# Logprob paths must forward these keys or ratios mix policies (unslothai/unsloth issue 6960).
GRPO_VISION_KEYS = (
    "pixel_values",
    "image_grid_thw",
    "pixel_attention_mask",
    "image_sizes",
    "spatial_shapes",
    "num_tiles",
    # One Gemma 4 field under two TRL names: pixel_position_ids in 1.0.x, image_position_ids from 1.1.0.
    "image_position_ids",
    "pixel_position_ids",
    "num_images",
    "token_type_ids",
    "mm_token_type_ids",
    # Qwen2-VL style video: patch rows by video, one grid row per video.
    "pixel_values_videos",
    "video_grid_thw",
    "second_per_grid_ts",
    "num_videos",
)

# Not model kwargs, so kept out of GRPO_VISION_KEYS. video_bank_rows: [n_videos, 2] (start, end) patch rows.
GRPO_VISION_INDEX_KEYS = ("video_bank_rows",)


def grpo_video_bank_supported():
    """unsloth emits the deduplicated video layout only when this is True; older chunkers would misslice it."""
    return True
pass
RL_REPLACEMENTS["grpo_video_bank_supported"] = grpo_video_bank_supported


def grpo_video_bank_rows(pixel_values_videos, video_bank_rows, vid_start, vid_end):
    """Patch rows of videos [vid_start, vid_end): a view when contiguous in the bank, else a copy."""
    rows = video_bank_rows[vid_start:vid_end]
    if rows.shape[0] == 0:
        return pixel_values_videos[:0]
    rows = rows.tolist()
    if all(rows[i][1] == rows[i + 1][0] for i in range(len(rows) - 1)):
        return pixel_values_videos[rows[0][0] : rows[-1][1]]
    return torch.cat([pixel_values_videos[a:b] for a, b in rows], dim = 0)
pass
RL_REPLACEMENTS["grpo_video_bank_rows"] = grpo_video_bank_rows


class _GrpoBankRows:
    # Built lazily: noncontiguous (repeated prompt) ranges copy; holding all costs memory.
    __slots__ = ("bank", "rows", "start", "end")

    def __init__(self, bank, rows, start, end):
        self.bank, self.rows, self.start, self.end = bank, rows, start, end

    def materialize(self):
        return grpo_video_bank_rows(self.bank, self.rows, self.start, self.end)


def _grpo_materialize_chunk(chunk):
    if not any(isinstance(value, _GrpoBankRows) for value in chunk.values()):
        return chunk
    return {key: (value.materialize() if isinstance(value, _GrpoBankRows) else value) for key, value in chunk.items()}


class _GrpoVisionChunks(list):
    """Builds items when read, so a forward loop holds one chunk's video rows at a time."""

    def __iter__(self):
        for chunk in list.__iter__(self):
            yield _grpo_materialize_chunk(chunk)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return _GrpoVisionChunks(list.__getitem__(self, index))
        return _grpo_materialize_chunk(list.__getitem__(self, index))


def grpo_get_vision_inputs(source):
    if source is None:
        return {}
    get = getattr(source, "get", None)
    if get is None:
        return {}
    out = {key: get(key, None) for key in GRPO_VISION_KEYS}
    for key in GRPO_VISION_INDEX_KEYS:
        value = get(key, None)
        if value is not None:
            out[key] = value
    return out
pass
RL_REPLACEMENTS["grpo_get_vision_inputs"] = grpo_get_vision_inputs


# Keys that unsloth up to 2026.9.4 hardcodes on the no-grad side; assumed when the companion is unreadable.
GRPO_RELEASED_VISION_KEYS = (
    "pixel_values",
    "image_grid_thw",
    "pixel_attention_mask",
    "image_sizes",
    "num_images",
    "token_type_ids",
    "mm_token_type_ids",
)

# Either marker in the installed unsloth's no-grad replacement means it reads GRPO_VISION_KEYS.
GRPO_SHARED_HELPER_MARKERS = ("grpo_get_vision_inputs", "grpo_vision_chunks")

_GRPO_COMPANION_VISION_KEYS = None


def grpo_companion_vision_keys():
    """Keys the installed unsloth also forwards on the no-grad side; extra gradient-side keys would mix policies."""
    global _GRPO_COMPANION_VISION_KEYS
    if _GRPO_COMPANION_VISION_KEYS is not None:
        return _GRPO_COMPANION_VISION_KEYS

    keys = GRPO_VISION_KEYS
    module = sys.modules.get("unsloth.models.rl_replacements")
    patcher = getattr(module, "grpo_trainer__get_per_token_logps_and_entropies", None)
    if patcher is None:
        # Not memoized: this can run before unsloth installs its RL replacements, so a later call must look again.
        return GRPO_VISION_KEYS

    source = None
    unreadable = False
    try:
        source = inspect.getsource(patcher)
    except (OSError, TypeError):
        # The companion exists but its source is unreadable: assume the released keys, and do not memoize that.
        source = None
        unreadable = True
    shares = source is not None and any(
        marker in source for marker in GRPO_SHARED_HELPER_MARKERS
    )
    if source is not None and not shares:
        named = tuple(
            key for key in GRPO_VISION_KEYS
            if '"%s"' % key in source or "'%s'" % key in source
        )
        # A no-grad pass naming no pixel_values is not understood: keep the full set, not silently disable vision.
        if "pixel_values" in named and len(named) != len(GRPO_VISION_KEYS):
            keys = named
            logger.warning(
                "Unsloth: the installed unsloth computes GRPO reference logprobs without "
                f"{', '.join(k for k in GRPO_VISION_KEYS if k not in named)}. Holding the "
                "gradient pass to the same inputs so both policies match. Upgrade unsloth to "
                "forward every vision kwarg on both paths."
            )
    if unreadable:
        logger.warning(
            "Unsloth: the installed unsloth's GRPO reference-logprob pass cannot be read, so "
            "which vision kwargs it forwards is unknown. Holding the gradient pass to the "
            "keys every released unsloth forwards, so both policies still match."
        )
        return GRPO_RELEASED_VISION_KEYS
    _GRPO_COMPANION_VISION_KEYS = keys
    return keys
pass
RL_REPLACEMENTS["grpo_companion_vision_keys"] = grpo_companion_vision_keys


_GRPO_COMPANION_PIXELS_WARNED = False


def grpo_shared_vision_inputs(source):
    """Keeps pixel_values even if the companion drops them: callers branch on it; grpo_vision_chunks removes them."""
    keys = grpo_companion_vision_keys()
    if len(keys) == len(GRPO_VISION_KEYS):
        return grpo_get_vision_inputs(source)
    return {
        key: value for key, value in grpo_get_vision_inputs(source).items()
        if key in keys or key in GRPO_VISION_INDEX_KEYS
    }
pass
RL_REPLACEMENTS["grpo_shared_vision_inputs"] = grpo_shared_vision_inputs


def grpo_companion_drops_pixels(vision):
    """Without image_grid_thw, a companion with its own chunk loop forwards no pixels to the reference policy."""
    if vision.get("pixel_values", None) is None:
        return False
    if vision.get("image_grid_thw", None) is not None:
        return False
    return len(grpo_companion_vision_keys()) != len(GRPO_VISION_KEYS)
pass
RL_REPLACEMENTS["grpo_companion_drops_pixels"] = grpo_companion_drops_pixels


def grpo_vision_chunks(vision, total_samples, batch_size):
    """Both logprob paths must slice with this; the axis per model family mirrors TRL's logprob function."""
    def _as_int_list(value):
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().reshape(-1).tolist()
        try:
            return [int(n) for n in value]
        except TypeError:
            return None

    def _first_dim_len(value):
        if value is None:
            return None
        if hasattr(value, "shape"):
            return value.shape[0]
        try:
            return len(value)
        except TypeError:
            return None

    pixel_values = vision.get("pixel_values", None)
    image_grid_thw = vision.get("image_grid_thw", None)
    pixel_attention_mask = vision.get("pixel_attention_mask", None)
    image_sizes = vision.get("image_sizes", None)
    spatial_shapes = vision.get("spatial_shapes", None)
    # Holds either spelling; must be forwarded under the key it arrived with, which is also the model kwarg name.
    image_position_ids = vision.get("image_position_ids", None)
    position_ids_key = "image_position_ids"
    if image_position_ids is None:
        image_position_ids = vision.get("pixel_position_ids", None)
        position_ids_key = "pixel_position_ids"
    token_type_ids = vision.get("token_type_ids", None)
    mm_token_type_ids = vision.get("mm_token_type_ids", None)
    num_images = _as_int_list(vision.get("num_images", None))
    num_tiles = _as_int_list(vision.get("num_tiles", None))

    # A count list is only a per-sample cumulative index when it has one entry per row.
    if num_images is not None and len(num_images) != total_samples:
        num_images = None
    if num_tiles is not None and len(num_tiles) != total_samples:
        num_tiles = None

    cum_imgs = None if num_images is None else torch.tensor([0] + num_images).cumsum(0)
    cum_tiles = None if num_tiles is None else torch.tensor([0] + num_tiles).cumsum(0)

    cum_rows = None
    if image_grid_thw is not None and pixel_values is not None and num_images is not None:
        rows_per_image = image_grid_thw.prod(dim = -1)
        rows_per_sample = torch.split(rows_per_image, num_images)
        rows_per_sample = torch.stack([s.sum() for s in rows_per_sample])
        # .item() in the loop below, so keep it on CPU or every chunk pays a sync.
        cum_rows = torch.cat(
            [
                torch.tensor([0], device = rows_per_sample.device),
                rows_per_sample.cumsum(0),
            ]
        ).cpu()

    total_images = None if num_images is None else sum(num_images)

    pixel_values_videos = vision.get("pixel_values_videos", None)
    video_grid_thw = vision.get("video_grid_thw", None)
    second_per_grid_ts = vision.get("second_per_grid_ts", None)
    num_videos = _as_int_list(vision.get("num_videos", None))
    if num_videos is not None and len(num_videos) != total_samples:
        num_videos = None
    cum_videos = cum_video_rows = None
    video_bank_rows = vision.get("video_bank_rows", None)
    if pixel_values_videos is not None and video_grid_thw is not None:
        if num_videos is None or sum(num_videos) != video_grid_thw.shape[0]:
            raise ValueError(
                "Unsloth: GRPO cannot tell which sample each video belongs to: "
                f"{video_grid_thw.shape[0]} videos over {total_samples} samples and no matching num_videos."
            )
        cum_videos = torch.tensor([0] + num_videos).cumsum(0)
        cum_video_rows = torch.cat([
            torch.zeros(1, dtype = torch.long),
            video_grid_thw.prod(dim = -1).cumsum(0).cpu(),
        ])
        if video_bank_rows is not None:
            video_bank_rows = torch.as_tensor(video_bank_rows).cpu()
            _bank_sizes = video_bank_rows[:, 1] - video_bank_rows[:, 0]
            if (
                video_bank_rows.shape[0] != video_grid_thw.shape[0]
                or not torch.equal(_bank_sizes, video_grid_thw.prod(dim = -1).cpu().to(_bank_sizes.dtype))
                or (video_bank_rows.numel() > 0 and int(video_bank_rows.max()) > pixel_values_videos.shape[0])
            ):
                raise ValueError(
                    "Unsloth: GRPO video_bank_rows does not match video_grid_thw / pixel_values_videos."
                )

    def _row_axis_is_images(value, flat_ndim):
        """Whether dim 0 counts images; padded layouts (SmolVLM, Idefics) keep samples first and have one more dim."""
        if value is None or total_images is None:
            return False
        if _first_dim_len(value) != total_images:
            return False
        if total_images != total_samples:
            # Length settles it; a rank test would misread LLaVA-NeXT's [n_images, max_patches, C, H, W].
            return True
        ndim = getattr(value, "ndim", None)
        if isinstance(ndim, int) and ndim > flat_ndim:
            return False
        return True

    def _image_sizes_slice(start, end, img_start, img_end):
        if image_sizes is None:
            return None
        if img_start is not None and _row_axis_is_images(image_sizes, 2):
            return image_sizes[img_start:img_end]
        return image_sizes[start:end]

    drop_pixels = grpo_companion_drops_pixels(vision)
    global _GRPO_COMPANION_PIXELS_WARNED
    if drop_pixels and not _GRPO_COMPANION_PIXELS_WARNED:
        _GRPO_COMPANION_PIXELS_WARNED = True
        logger.warning(
            "Unsloth: the installed unsloth computes GRPO reference logprobs with a chunk "
            "loop of its own, and that loop forwards no pixel_values for a model without "
            "image_grid_thw. Holding the gradient pass to the same inputs, so both policies "
            "match, which means this run trains on the text of these samples. Upgrade "
            "unsloth to train on the images."
        )

    chunks = []
    current_pixel_idx = 0
    for start in range(0, total_samples, batch_size):
        end = min(start + batch_size, total_samples)
        chunk = {}
        if token_type_ids is not None:
            chunk["token_type_ids"] = token_type_ids[start:end]
        if mm_token_type_ids is not None:
            chunk["mm_token_type_ids"] = mm_token_type_ids[start:end]

        img_start = img_end = None
        if cum_imgs is not None:
            img_start, img_end = int(cum_imgs[start]), int(cum_imgs[end])
        vid_start = vid_end = 0
        if cum_videos is not None:
            vid_start, vid_end = int(cum_videos[start]), int(cum_videos[end])
        if vid_end > vid_start:
            if video_bank_rows is not None:
                chunk["pixel_values_videos"] = _GrpoBankRows(
                    pixel_values_videos, video_bank_rows, vid_start, vid_end,
                )
            else:
                chunk["pixel_values_videos"] = pixel_values_videos[
                    int(cum_video_rows[vid_start]) : int(cum_video_rows[vid_end])
                ]
            chunk["video_grid_thw"] = video_grid_thw[vid_start:vid_end]
            if second_per_grid_ts is not None:
                chunk["second_per_grid_ts"] = second_per_grid_ts[vid_start:vid_end]

        # Vision towers fail on empty image tensors, so text-only chunks pass none.
        if (img_start is not None and img_start == img_end) or _first_dim_len(pixel_values) == 0:
            chunks.append(chunk)
            continue

        if pixel_values is None:
            if image_sizes is not None:
                chunk["image_sizes"] = _image_sizes_slice(start, end, img_start, img_end)
            chunks.append(chunk)
            continue

        if image_grid_thw is not None:
            if num_images is None:
                grid_slice = image_grid_thw[start:end]
                batch_pixel_count = grid_slice.prod(dim = -1).sum().item()
                start_pixel_idx = current_pixel_idx
                end_pixel_idx = current_pixel_idx + batch_pixel_count
                current_pixel_idx = end_pixel_idx
            else:
                start_pixel_idx = cum_rows[start].item()
                end_pixel_idx = cum_rows[end].item()
                grid_slice = image_grid_thw[img_start:img_end]
            chunk["image_grid_thw"] = grid_slice
            chunk["pixel_values"] = pixel_values[start_pixel_idx:end_pixel_idx]
            if pixel_attention_mask is not None:
                if img_start is not None and pixel_attention_mask.shape[0] == image_grid_thw.shape[0]:
                    chunk["pixel_attention_mask"] = pixel_attention_mask[img_start:img_end]
                elif (
                    pixel_attention_mask.shape[0] == pixel_values.shape[0]
                    and pixel_attention_mask.shape[0] != total_samples
                ):
                    chunk["pixel_attention_mask"] = pixel_attention_mask[start_pixel_idx:end_pixel_idx]
                else:
                    chunk["pixel_attention_mask"] = pixel_attention_mask[start:end]
            if image_sizes is not None:
                chunk["image_sizes"] = _image_sizes_slice(start, end, img_start, img_end)
        elif image_position_ids is not None:
            if img_start is None:
                chunk["pixel_values"] = pixel_values[start:end]
                chunk[position_ids_key] = image_position_ids[start:end]
            else:
                chunk["pixel_values"] = pixel_values[img_start:img_end]
                chunk[position_ids_key] = image_position_ids[img_start:img_end]
            if pixel_attention_mask is not None:
                chunk["pixel_attention_mask"] = pixel_attention_mask[start:end]
            if image_sizes is not None:
                chunk["image_sizes"] = _image_sizes_slice(start, end, img_start, img_end)
        elif spatial_shapes is not None:
            if cum_tiles is not None:
                tile_start, tile_end = int(cum_tiles[start]), int(cum_tiles[end])
            elif img_start is not None and _first_dim_len(spatial_shapes) == total_images:
                tile_start, tile_end = img_start, img_end
            else:
                tile_start, tile_end = start, end
            chunk["pixel_values"] = pixel_values[tile_start:tile_end]
            chunk["spatial_shapes"] = spatial_shapes[tile_start:tile_end]
            if pixel_attention_mask is not None:
                chunk["pixel_attention_mask"] = pixel_attention_mask[tile_start:tile_end]
            if image_sizes is not None:
                chunk["image_sizes"] = _image_sizes_slice(start, end, img_start, img_end)
        elif cum_tiles is not None:
            tile_start, tile_end = int(cum_tiles[start]), int(cum_tiles[end])
            chunk["pixel_values"] = pixel_values[tile_start:tile_end]
            if pixel_attention_mask is not None:
                chunk["pixel_attention_mask"] = pixel_attention_mask[start:end]
            if image_sizes is not None:
                chunk["image_sizes"] = _image_sizes_slice(start, end, img_start, img_end)
        else:
            # Flattened pixels are [N, C, H, W], one row per image; padded ones are sliced by sample.
            if img_start is not None and _row_axis_is_images(pixel_values, 4):
                chunk["pixel_values"] = pixel_values[img_start:img_end]
            else:
                chunk["pixel_values"] = pixel_values[start:end]
            if pixel_attention_mask is not None:
                chunk["pixel_attention_mask"] = pixel_attention_mask[start:end]
            if image_sizes is not None:
                chunk["image_sizes"] = _image_sizes_slice(start, end, img_start, img_end)
        if drop_pixels:
            # Dropped on the forwarded chunk because callers branch on pixel_values; the companion drops the mask too.
            chunk.pop("pixel_values", None)
            chunk.pop("pixel_attention_mask", None)
        chunks.append(chunk)
    return _GrpoVisionChunks(chunks) if video_bank_rows is not None else chunks
pass
RL_REPLACEMENTS["grpo_vision_chunks"] = grpo_vision_chunks


GRPO_ROLLOUT_RS_OPTIONS = (
    "token_k1", "token_k2", "token_k3",
    "seq_sum_k1", "seq_sum_k2", "seq_sum_k3",
    "seq_mean_k1", "seq_mean_k2", "seq_mean_k3",
    "seq_max_k2", "seq_max_k3",
)

def grpo_parse_is_clip(spec, mode):
    """Parse "lower_upper" (either side may be empty); runs after GRPOConfig validation, so it checks bounds itself."""
    if "_" not in str(spec):
        # A bare "2.0" would otherwise become a lower bound and floor / reject every on-policy ratio.
        raise ValueError(
            f"Unsloth: UNSLOTH_GRPO_VLLM_IS_CLIP must be 'lower_upper' (either side may be empty, "
            f"e.g. '_{spec}' for an upper cap), got {spec!r}."
        )
    lower, _, upper = str(spec).partition("_")
    lower = float(lower) if lower.strip() else None
    upper = float(upper) if upper.strip() else None
    if (lower is not None and not (0 <= lower < math.inf)) or (upper is not None and not (0 < upper < math.inf)):
        raise ValueError(f"Unsloth: UNSLOTH_GRPO_VLLM_IS_CLIP needs a finite lower >= 0 and upper > 0, got {spec!r}.")
    if lower is not None and upper is not None and lower >= upper:
        # Equal bounds make truncate a constant weight and mask modes keep only ratios equal to it.
        raise ValueError(f"Unsloth: UNSLOTH_GRPO_VLLM_IS_CLIP lower bound must be below the upper bound in {spec!r}.")
    if lower is None and upper is None and str(mode).endswith("_truncate"):
        raise ValueError(f"Unsloth: UNSLOTH_GRPO_VLLM_IS_CLIP={spec!r} gives no bound for {mode}.")
    return lower, upper

def grpo_parse_rollout_rs(options, thresholds):
    """Parse verl rollout_rs strings into (option, lower_log, upper); k1 takes ratio bounds, returned in log space.

    k1 bounds limit vLLM / trainer: limits published for trainer / vLLM swap and invert, 0.99_1.001 -> 0.999_1.0101.
    """
    if options is None or not str(options).strip():
        return None
    names = []
    for name in str(options).split(","):
        name = name.strip()
        if not name: continue
        if name not in GRPO_ROLLOUT_RS_OPTIONS:
            raise ValueError(f"Unsloth: unknown rollout rejection option {name}; choose from {GRPO_ROLLOUT_RS_OPTIONS}.")
        if name not in names: names.append(name)
    if not names:
        return None
    if thresholds is None or not str(thresholds).strip():
        raise ValueError(
            "Unsloth: UNSLOTH_GRPO_ROLLOUT_RS needs UNSLOTH_GRPO_ROLLOUT_RS_THRESHOLD, for example 0.95_1.05 for seq_mean_k1. "
            "k1 limits the ratio vLLM / trainer, so limits for trainer / vLLM like 0.99_1.001 become 0.999_1.0101 here. "
            "k2 and k3 take one upper limit on the divergence, for example 0.001 for seq_mean_k3."
        )
    specs = [x.strip() for x in str(thresholds).split(",") if x.strip()]
    if len(specs) not in (1, len(names)):
        raise ValueError(f"Unsloth: give one rollout rejection threshold or {len(names)}, got {len(specs)}.")
    if len(specs) == 1: specs = specs * len(names)
    parsed = []
    for name, spec in zip(names, specs):
        if name.endswith("k1"):
            if "_" in spec:
                lower, upper = (float(x) for x in spec.split("_", 1))
            else:
                upper = float(spec)
                lower = 1.0 / upper
            if not (0 < lower <= upper < math.inf):
                raise ValueError(f"Unsloth: rollout rejection bounds for {name} must be finite with 0 < lower <= upper, got {spec}.")
            parsed.append((name, math.log(lower), math.log(upper)))
        else:
            if "_" in spec:
                raise ValueError(f"Unsloth: {name} takes a single upper bound, got {spec}.")
            upper = float(spec)
            if not (0 < upper < math.inf):
                raise ValueError(f"Unsloth: rollout rejection threshold for {name} must be positive and finite, got {spec}.")
            parsed.append((name, None, upper))
    return tuple(parsed)
pass
RL_REPLACEMENTS["grpo_parse_rollout_rs"] = grpo_parse_rollout_rs


def grpo_rollout_rs_keep(log_ratio, mask, rollout_rs):
    """Keep in sync with grpo_compute_loss: it is copied into the compiled trainer, so it inlines these steps."""
    with torch.no_grad():
        rs_log_ratio = torch.clamp(torch.nan_to_num(log_ratio * mask, nan = 0.0), min = -20.0, max = 20.0)
        rs_mask = mask.to(rs_log_ratio.dtype)
        rs_count = rs_mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        rs_keep = torch.ones_like(rs_log_ratio)
        for rs_option, rs_lower, rs_upper in rollout_rs:
            if rs_option.endswith("k1"):
                rs_stat = -rs_log_ratio
            elif rs_option.endswith("k2"):
                rs_stat = 0.5 * rs_log_ratio * rs_log_ratio
            else:
                rs_stat = torch.expm1(rs_log_ratio) - rs_log_ratio
            rs_stat = rs_stat * rs_mask
            if rs_option.startswith("seq_sum"):
                rs_stat = rs_stat.sum(dim=-1, keepdim=True)
            elif rs_option.startswith("seq_mean"):
                rs_stat = rs_stat.sum(dim=-1, keepdim=True) / rs_count
            elif rs_option.startswith("seq_max"):
                rs_stat = rs_stat.amax(dim=-1, keepdim=True)
            if rs_lower is not None:
                rs_pass = (rs_stat >= rs_lower) & (rs_stat <= rs_upper)
            else:
                rs_pass = rs_stat <= rs_upper
            rs_keep = rs_keep * rs_pass.to(rs_keep.dtype)
        return rs_keep > 0
pass
RL_REPLACEMENTS["grpo_rollout_rs_keep"] = grpo_rollout_rs_keep


def grpo_parse_rollout_rs_normalize(value):
    """"original" keeps every completion token in the token-mean normaliser; "retained" only those rollout_rs keeps."""
    value = str(value or "original").strip().lower()
    if value not in ("original", "retained"):
        raise ValueError(f"Unsloth: UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE must be 'original' or 'retained', got {value!r}.")
    return value
pass
RL_REPLACEMENTS["grpo_parse_rollout_rs_normalize"] = grpo_parse_rollout_rs_normalize


def _grpo_rollout_rs_loss_window(trainer, b, old, ltk):
    """Returns (loss mask, rollout logps, narrow); narrow: a row pads its prompt more than pi_old's window holds."""
    lineup = "Unsloth: UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE=retained cannot line up the buffered old-policy logprobs with the completion mask."
    mask = b["completion_mask"]
    prompt_ids, prompt_mask, ids = b.get("prompt_ids", None), b.get("prompt_mask", None), b.get("completion_ids", None)
    pad_token_id = getattr(getattr(trainer, "processing_class", None), "pad_token_id", None)
    if prompt_ids is None or prompt_mask is None or ids is None or pad_token_id is None:
        raise ValueError(lineup)
    input_ids = torch.cat([prompt_ids, ids], dim = 1)
    attention_mask = torch.cat([prompt_mask, mask.to(prompt_mask.dtype)], dim = 1)
    ref = b.get("ref_per_token_logps", None)
    # No host read: without a kept pad-id token the mask is the id rule (see grpo_prompt_real_mask).
    real = grpo_prompt_real_mask(
        input_ids, attention_mask, ltk, pad_token_id, eos_token_ids = grpo_trainer_eos_token_ids(trainer), host_read = False,
    )
    from_mask = getattr(trainer, "_unsloth_grpo_logps_prompt_from_mask", False)
    if real is not None and not (
        (from_mask or getattr(old, "_unsloth_grpo_prompt_from_mask", False)) and (ref is None or from_mask)
    ):
        real = None
    if real is not None:
        left_pad = (~real[:, :-ltk]).sum(dim = 1)
    else:
        left_pad = calculate_pad_tokens_in_prompt(input_ids, ltk, pad_token_id)
    eos_rows = grpo_pad_is_eos_rows(trainer, input_ids[:, -ltk:], completion_mask = mask)
    cover = getattr(trainer, "_unsloth_grpo_logps_cover_eos", False)
    if real is not None or (eos_rows is not None and not (
        (cover or getattr(old, "_unsloth_grpo_covers_eos", False)) and (ref is None or cover)
    )):
        eos_rows = None
    # max_left_pad is the generation batch's, so a micro-batch slice can pad less than the window allows.
    max_left_pad = old.shape[1] - ltk
    narrow = left_pad.max() > max_left_pad
    if real is None:
        packed = left_pack_padding(input_ids, pad_token_id)
    else:
        order = torch.argsort(real, dim = 1, descending = True, stable = True)
        packed, real = torch.gather(input_ids, 1, order), torch.gather(real, 1, order)
    window = packed[:, -(ltk + max_left_pad):]
    loss_mask = create_completion_attention_mask(
        window, left_pad, max_left_pad, pad_token_id, eos_rows = eos_rows,
        real_mask = None if real is None else real[:, -window.shape[1]:],
    ).to(mask.dtype)
    sampling = align_logprobs_with_mask(b["sampling_per_token_logps"], loss_mask)
    loss_mask = align_completion_tool_mask(b.get("tool_mask", None), loss_mask)
    if getattr(trainer, "mask_truncated_completions", False):
        loss_mask = loss_mask * (mask.sum(dim = 1, keepdim = True) > 0).to(loss_mask.dtype)
    return loss_mask, sampling, narrow
pass


_ROLLOUT_RS_RETAINED_KEY = "unsloth_rollout_rs_retained_items"
def grpo_rollout_rs_retained_items(trainer, rollout_rs):
    """Retained tokens over all processes, cached on the buffers: the buffered logprobs fix the keep mask."""
    buffers = getattr(trainer, "_buffered_inputs", None)
    if not buffers or not all(isinstance(b, dict) for b in buffers):
        raise ValueError("Unsloth: UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE=retained with cispo / dapo / vespo needs the buffered generation batch.")
    cached = buffers[0].get(_ROLLOUT_RS_RETAINED_KEY, None)
    if cached is not None:
        return cached
    total = None
    narrow = []
    for b in buffers:
        old = b.get("old_per_token_logps", None)
        sampling = b.get("sampling_per_token_logps", None)
        if old is None or sampling is None:
            raise ValueError(
                "Unsloth: UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE=retained with cispo / dapo / vespo needs old-policy "
                "logprobs scored at generation (set UNSLOTH_GRPO_OLD_LOGPS_FROM_POLICY=0), not rollout logprobs as "
                "pi_old. grpo / bnpo / sapo count retained tokens per micro-batch and need neither."
            )
        mask = b["completion_mask"]
        ltk = mask.shape[1]
        window = None
        # As in the loss, pixel values mark a vision batch; vision rows keep TRL's mask.
        vision = grpo_shared_vision_inputs(b)
        is_vision = vision.get("pixel_values", None) is not None or vision.get("pixel_values_videos", None) is not None
        if not is_vision and (old.shape[1] != ltk or b.get("prompt_ids", None) is not None):
            # Text path: the loss scores the left-packed window (pi_old's width); replay its mask there.
            window = _grpo_rollout_rs_loss_window(trainer, b, old, ltk)
        if window is not None:
            # Count exactly the tokens the text loss scores, with the tool mask aligned onto the window.
            mask, sampling, window_narrow = window
            if old.shape[1] != ltk:
                narrow.append(window_narrow)
        else:
            # The loss scores vision rows with TRL's mask times the tool mask.
            mask = align_completion_tool_mask(b.get("tool_mask", None), mask)
        keep = grpo_rollout_rs_keep(old - sampling, mask, rollout_rs) & mask.to(torch.bool)
        old._unsloth_rollout_rs_keep = keep
        count = keep.sum().to(torch.float32)
        total = count if total is None else total + count
    if narrow and bool(torch.stack(narrow).any()):
        raise ValueError("Unsloth: UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE=retained cannot line up the buffered old-policy logprobs with the completion mask.")
    if torch.distributed.is_available() and torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        torch.distributed.all_reduce(total, op = torch.distributed.ReduceOp.SUM)
    for b in buffers:
        b[_ROLLOUT_RS_RETAINED_KEY] = total
    return total
pass
RL_REPLACEMENTS["grpo_rollout_rs_retained_items"] = grpo_rollout_rs_retained_items


# Bound on log ratios before exp in the chi2 metrics and the IS ratio (verl SAFETY_BOUND).
_ROLLOUT_LOG_RATIO_BOUND = 20.0
# Fields pooled by max (a min is stored negated); every other field is a sum.
_ROLLOUT_STATS_MAX = (3, 19, 20, 22, 23)
_ROLLOUT_STATS_LEN = 28


def grpo_rollout_mismatch_stats(old_logps, sampling_logps, mask, is_weights, clip_max = None, clip_min = None, logps = True):
    """Poolable float64 sums, k1 / k3 as in verl; pass logps = False when the inputs are a log ratio and zeros."""
    with torch.no_grad():
        old = old_logps.to(torch.float64)
        sampling = sampling_logps.to(torch.float64)
        log_ratio = old - sampling
        # Tokens vLLM could not score (NaN) carry no divergence information.
        keep = mask.to(torch.bool) & ~torch.isnan(log_ratio)
        maskd = keep.to(torch.float64)
        log_ratio = torch.nan_to_num(log_ratio, nan = 0.0) * maskd
        # verl does not clamp to +-20 here; 670 only keeps the float64 sums finite (exp overflows at 709.8).
        log_ratio = torch.clamp(log_ratio, min = -670.0, max = 670.0)
        k3 = (torch.expm1(log_ratio) - log_ratio) * maskd
        w = torch.broadcast_to(is_weights.to(torch.float64), maskd.shape) * maskd
        rejected = ((w == 0) & keep).to(torch.float64)
        counts = maskd.sum(-1)
        rows = (counts > 0).to(torch.float64)
        zero = log_ratio.new_zeros(())
        neg_inf = log_ratio.new_full((), float("-inf"))
        bound = _ROLLOUT_LOG_RATIO_BOUND
        row_log_ratio = log_ratio.sum(-1)
        row_mean_log_ratio = row_log_ratio / counts.clamp(min = 1.0)
        chi2 = [
            (torch.exp(2.0 * torch.clamp(log_ratio, min = -bound, max = bound)) * maskd).sum(),
            (torch.exp(2.0 * torch.clamp(row_log_ratio, min = -bound, max = bound)) * rows).sum(),
            (torch.exp(2.0 * torch.clamp(row_mean_log_ratio, min = -bound, max = bound)) * rows).sum(),
        ]
        if logps:
            # Per row mean logps over the scored tokens, as verl's masked_mean(axis = -1).
            train_mean = (torch.nan_to_num(old, nan = 0.0, neginf = -670.0, posinf = 670.0) * maskd).sum(-1) / counts.clamp(min = 1.0)
            rollout_mean = (torch.nan_to_num(sampling, nan = 0.0, neginf = -670.0, posinf = 670.0) * maskd).sum(-1) / counts.clamp(min = 1.0)
            diff = rollout_mean - train_mean
            valid = rows.to(torch.bool)
            ppl = [
                rows.sum(),
                (torch.exp(torch.clamp(-train_mean, max = 670.0)) * rows).sum(),
                (-train_mean * rows).sum(),
                (torch.exp(torch.clamp(-rollout_mean, max = 670.0)) * rows).sum(),
                (-rollout_mean * rows).sum(),
                (diff * rows).sum(),
                (diff.abs() * rows).sum(),
                diff.masked_fill(~valid, float("-inf")).amax() if diff.numel() > 0 else neg_inf,
                (-diff).masked_fill(~valid, float("-inf")).amax() if diff.numel() > 0 else neg_inf,
                (torch.exp(torch.clamp(diff, max = 670.0)) * rows).sum(),
            ]
        else:
            ppl = [zero] * 7 + [neg_inf, neg_inf, zero]
        if clip_max is not None and float(clip_max) > 0:
            upper = math.log(float(clip_max))
            # Unset lower bound: 1 / clip_max (verl's default); an explicit 0 means no lower bound.
            if clip_min is None:
                lower = -upper
            else:
                lower = math.log(float(clip_min)) if float(clip_min) > 0 else float("-inf")
            bounds = [((log_ratio > upper) & keep).sum().to(torch.float64),
                      ((log_ratio < lower) & keep).sum().to(torch.float64), maskd.sum()]
        else:
            bounds = [zero, zero, zero]
        # Bitwise: also right for a log ratio against zeros (logps = False).
        differ = ((old != sampling) & keep).sum().to(torch.float64)
        return torch.stack([
            maskd.sum(),
            (-log_ratio).sum(),
            k3.sum(),
            k3.amax() if k3.numel() > 0 else zero,
            w.sum(),
            (w * w).sum(),
            rejected.sum(),
            rows.sum(),
            ((rejected.sum(-1) > 0).to(torch.float64) * rows).sum(),
            *chi2,
            *ppl,
            w.masked_fill(~keep, float("-inf")).amax() if w.numel() > 0 else neg_inf,
            (-w).masked_fill(~keep, float("-inf")).amax() if w.numel() > 0 else neg_inf,
            *bounds,
            differ,
        ])
pass
RL_REPLACEMENTS["grpo_rollout_mismatch_stats"] = grpo_rollout_mismatch_stats


def grpo_rollout_stats_reduce(stacked):
    stacked = stacked.to(torch.float64)
    is_max = torch.zeros(stacked.shape[-1], dtype = torch.bool, device = stacked.device)
    is_max[list(_ROLLOUT_STATS_MAX)] = True
    return torch.where(is_max, stacked.amax(0), stacked.sum(0))
pass
RL_REPLACEMENTS["grpo_rollout_stats_reduce"] = grpo_rollout_stats_reduce


def _grpo_warn_rejected(trainer, metrics):
    """Warn once when at least half of the answer tokens are rejected, and once more when all of them are."""
    rejected = metrics.get("sampling/importance_sampling_rejected_frac", None) or 0.0
    level = 2 if rejected >= 1.0 else 1 if rejected >= 0.5 else 0
    # Decide on whole steps: the metrics pool micro-batches, and the first one can be rejected by chance.
    whole_step = getattr(getattr(trainer, "accelerator", None), "sync_gradients", True)
    if level <= getattr(trainer, "_unsloth_grpo_rejected_warned", 0) or not whole_step:
        return
    trainer._unsloth_grpo_rejected_warned = level
    share = "every GRPO answer token" if level == 2 else f"{rejected:.0%} of the GRPO answer tokens"
    effect = "these steps learn nothing from their answers" if level == 2 else "only the rest is learned from"
    logger.warning(
        f"Unsloth: {share} since the last log was rejected because the trainer and vLLM differ too much "
        f"(KL per token {metrics.get('sampling/rollout_kl_k3/mean', 0.0):.4f}), so {effect}. Check the rollout "
        "precision, sampling penalties and the weight sync, or widen UNSLOTH_GRPO_ROLLOUT_RS_THRESHOLD "
        "(the clip limits for a *_mask correction mode)."
    )


def grpo_warn_rollout_mismatch(trainer, metrics):
    """Thresholds are verl's rule of thumb: ESS below 0.3 or token chi2 above 1."""
    # The metrics are already pooled over every rank.
    if not getattr(getattr(trainer, "accelerator", None), "is_main_process", True):
        return
    _grpo_warn_rejected(trainer, metrics)
    if getattr(trainer, "_unsloth_grpo_mismatch_warned", False):
        return
    ess = metrics.get("sampling/importance_sampling_ess", None)
    chi2 = metrics.get("sampling/rollout_chi2_token", None)
    found = []
    if ess is not None and 0.0 < ess < 0.3:
        found.append(f"importance sampling ESS {ess:.3f} < 0.3")
    if chi2 is not None and chi2 > 1.0:
        found.append(f"token chi2 {chi2:.3f} > 1.0")
    if not found:
        return
    try:
        trainer._unsloth_grpo_mismatch_warned = True
    except Exception:
        pass
    message = (
        "Unsloth: large GRPO train / rollout mismatch (" + ", ".join(found) + "). The vLLM rollouts differ "
        "enough from the trainer's policy that importance sampling weights are dominated by a few tokens; "
        "check the rollout precision (fp16 / FP8 KV cache), sampling penalties and the weight sync."
    )
    try:
        logger.warning(message)
    except Exception:
        import warnings as _warnings
        _warnings.warn(message)
pass
RL_REPLACEMENTS["grpo_warn_rollout_mismatch"] = grpo_warn_rollout_mismatch


def grpo_rollout_mismatch_metrics(stats):
    """ESS = (sum w)^2 / (N sum w^2) of the applied IS weights, verl's rollout_is_eff_sample_size."""
    stats = [float(x) for x in stats.tolist()]
    n, k1, k3, k3_max, w1, w2, rej, rows, rej_rows = stats[:9]
    metrics = {
        "sampling/rollout_kl_k1/mean": k1 / max(n, 1.0),
        "sampling/rollout_kl_k3/mean": k3 / max(n, 1.0),
        "sampling/rollout_kl_k3/max": k3_max,
        "sampling/importance_sampling_ess": (w1 * w1) / (n * w2) if n > 0 and w2 > 0 else 0.0,
        "sampling/importance_sampling_rejected_frac": rej / max(n, 1.0),
        "sampling/importance_sampling_rejected_seq_frac": rej_rows / max(rows, 1.0),
    }
    if len(stats) < _ROLLOUT_STATS_LEN:
        return metrics
    rho2, seq2, geo2, ppl_rows = stats[9:13]
    if n > 0:
        mean_w = w1 / n
        metrics["sampling/rollout_chi2_token"] = rho2 / n - 1.0
        metrics["sampling/importance_sampling_weight/mean"] = mean_w
        metrics["sampling/importance_sampling_weight/std"] = math.sqrt(max(w2 / n - mean_w * mean_w, 0.0)) if n > 1 else 0.0
        metrics["sampling/importance_sampling_weight/max"] = stats[22]
        metrics["sampling/importance_sampling_weight/min"] = -stats[23]
        metrics["sampling/rollout_logprobs_mismatch_count"] = stats[27]
    if rows > 0:
        metrics["sampling/rollout_chi2_seq"] = seq2 / rows - 1.0
        metrics["sampling/rollout_chi2_seq_geometric"] = geo2 / rows - 1.0
    if ppl_rows > 0:
        metrics["sampling/training_ppl"] = stats[13] / ppl_rows
        metrics["sampling/training_log_ppl"] = stats[14] / ppl_rows
        metrics["sampling/rollout_ppl"] = stats[15] / ppl_rows
        metrics["sampling/rollout_log_ppl"] = stats[16] / ppl_rows
        metrics["sampling/log_ppl_diff/mean"] = stats[17] / ppl_rows
        metrics["sampling/log_ppl_diff/abs_mean"] = stats[18] / ppl_rows
        metrics["sampling/log_ppl_diff/max"] = stats[19]
        metrics["sampling/log_ppl_diff/min"] = -stats[20]
        metrics["sampling/ppl_ratio"] = stats[21] / ppl_rows
    if stats[26] > 0:
        metrics["sampling/importance_sampling_ratio_fraction_high"] = stats[24] / stats[26]
        metrics["sampling/importance_sampling_ratio_fraction_low"] = stats[25] / stats[26]
    return metrics
pass
RL_REPLACEMENTS["grpo_rollout_mismatch_metrics"] = grpo_rollout_mismatch_metrics


_ROLLOUT_BUCKETS = ("p_gt_0.9", "p_0.1_0.9", "p_lt_0.1")


def grpo_rollout_bucket_stats(train_logps, sampling_logps, mask, entropies = None):
    """The negative logps are surprisals, not entropies: under a mismatch the policy one is a cross-entropy."""
    with torch.no_grad():
        train = train_logps.detach().to(device = "cpu", dtype = torch.float64)
        sampling = sampling_logps.detach().to(device = "cpu", dtype = torch.float64)
        keep = mask.detach().to(device = "cpu", dtype = torch.bool) & torch.isfinite(train) & torch.isfinite(sampling)
        diff = torch.where(keep, (train - sampling).abs(), torch.zeros_like(train))
        p = torch.where(keep, sampling.exp(), torch.zeros_like(sampling))
        high, low = p > 0.9, p < 0.1
        out = []
        for inside in (keep & high, keep & ~high & ~low, keep & low):
            out.append(inside.to(torch.float64).sum())
            out.append(torch.where(inside, diff, torch.zeros_like(diff)).sum())
        zero = torch.zeros_like(train)
        out.append(torch.where(keep, -train, zero).sum())
        out.append(torch.where(keep, -sampling, zero).sum())
        if entropies is not None and entropies.shape == train.shape:
            entropies = entropies.detach().to(device = "cpu", dtype = torch.float64)
            scored = mask.detach().to(device = "cpu", dtype = torch.bool) & torch.isfinite(entropies)
            out.append(scored.to(torch.float64).sum())
            out.append(torch.where(scored, entropies, zero).sum())
        else:
            out.extend([zero.new_zeros(()), zero.new_zeros(())])
        return torch.stack(out)
pass
RL_REPLACEMENTS["grpo_rollout_bucket_stats"] = grpo_rollout_bucket_stats


def grpo_rollout_bucket_metrics(stats):
    stats = [float(x) for x in stats.tolist()]
    counts = stats[0:6:2]
    total = sum(counts)
    metrics = {}
    for name, count, abs_sum in zip(_ROLLOUT_BUCKETS, counts, stats[1:6:2]):
        metrics[f"sampling/logp_abs_diff/{name}"] = abs_sum / count if count > 0 else 0.0
        metrics[f"sampling/token_frac/{name}"] = count / total if total > 0 else 0.0
    metrics["sampling/policy_nll/mean"] = stats[6] / total if total > 0 else 0.0
    metrics["sampling/rollout_nll/mean"] = stats[7] / total if total > 0 else 0.0
    if stats[8] > 0:
        metrics["sampling/policy_entropy/mean"] = stats[9] / stats[8]
    return metrics
pass
RL_REPLACEMENTS["grpo_rollout_bucket_metrics"] = grpo_rollout_bucket_metrics


def grpo_rollout_logps_as_old(sampling_logps, old_logps = None):
    """Sampling is dropped so no importance weight multiplies pi_theta / pi_rollout twice (verl bypass_mode)."""
    if sampling_logps is None:
        raise ValueError("Unsloth: rollout_logps_as_old needs the rollout engine's sampling logprobs.")
    if old_logps is not None:
        raise ValueError("Unsloth: rollout_logps_as_old batches must not carry trainer-scored old logprobs.")
    return sampling_logps.to(torch.float32), None
pass
RL_REPLACEMENTS["grpo_rollout_logps_as_old"] = grpo_rollout_logps_as_old


def grpo_score_centering_k(trainer, loss_kwargs, rollout_logps_as_old = False, kept_set_scoring = False):
    """Head size k, or 0 when the head and the sampled token would not share one weight or q is not the sampler's."""
    from unsloth_zoo.score_centering import score_centering_top_k
    k = score_centering_top_k()
    if not k:
        return 0
    reason = None
    # Hints name every setting still needed: UNTRUNCATED_LOGPROBS=0 alone lands on automatic kept-set scoring.
    is_correction = getattr(trainer, "use_vllm", False) and loss_kwargs.get("vllm_importance_sampling_correction", False)
    bypass_hint = "" if rollout_logps_as_old or not is_correction else " and UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD=1"
    if kept_set_scoring:
        reason = ("needs full-vocabulary trainer logprobs, but kept-set scoring is on (truncated vLLM sampling; "
                  f"set UNSLOTH_GRPO_TRUNCATED_SUPPORT=0{bypass_hint}, or sample without top_k / top_p / min_p)")
    elif grpo_rollout_logprobs_untruncated(trainer) and grpo_sampling_support(trainer) is not None:
        reason = ("needs the sampler's own logprobs, but this vLLM engine returns them from before "
                  "top_k / top_p / min_p (set UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS=0 and "
                  f"UNSLOTH_GRPO_TRUNCATED_SUPPORT=0{bypass_hint}, or sample without those filters)")
    elif not rollout_logps_as_old and getattr(trainer, "use_vllm", False) \
            and loss_kwargs.get("vllm_importance_sampling_correction", False):
        reason = ("with the vLLM importance-sampling correction needs bypass mode "
                  "(UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD=1), so the head and the sampled token share one weight")
    if reason is None and getattr(trainer, "use_vllm", False):
        blockers = grpo_truncated_support_blockers(trainer)
        if blockers:
            reason = ("needs the vLLM sampler's q to be the policy's own distribution, but the rollouts use "
                      + ", ".join(blockers))
    if reason is None:
        return k
    if not getattr(trainer, "_unsloth_score_centering_off_warned", False):
        from unsloth_zoo.log import logger as _zoo_logger
        _zoo_logger.warning(f"Unsloth: score centering {reason}. Score centering is off for this run.")
        trainer._unsloth_score_centering_off_warned = True
    return 0
pass
RL_REPLACEMENTS["grpo_score_centering_k"] = grpo_score_centering_k


def grpo_score_centering_term(trainer, loss_kwargs, head_list, head_ids, sampler_head_logps, completion_mask,
                              rollout_logps_as_old = False, training = True):
    """[B, T] correction with gradient to the trainer head log-probs, or None when the heads do not fit the batch."""
    from unsloth_zoo.score_centering import score_centering_correction, score_centering_weight_fn
    if not head_list:
        return None
    train_head = torch.cat(head_list, dim = 0)
    if train_head.shape[:2] != completion_mask.shape or head_ids.shape != train_head.shape:
        if not getattr(trainer, "_unsloth_score_centering_shape_warned", False):
            from unsloth_zoo.log import logger as _zoo_logger
            _zoo_logger.warning(
                f"Unsloth: score centering heads {tuple(train_head.shape)} do not match the completion mask "
                f"{tuple(completion_mask.shape)}; this batch trains without the centering term."
            )
            trainer._unsloth_score_centering_shape_warned = True
        return None
    # grpo_score_centering_k admits only bypass mode (head shares the token's IS rule) or no IS weight.
    is_on = rollout_logps_as_old
    weight_fn = score_centering_weight_fn(
        loss_kwargs.get("vllm_importance_sampling_mode", None) if is_on else None,
        loss_kwargs.get("vllm_importance_sampling_clip_min", None),
        loss_kwargs.get("vllm_importance_sampling_clip_max", None),
    )
    sampler_head_logps = sampler_head_logps.to(train_head.device)
    head_mask = (head_ids >= 0).to(train_head.device) & completion_mask.to(torch.bool).unsqueeze(-1)
    correction, q_mass, p_mass = score_centering_correction(train_head, sampler_head_logps, weight_fn, head_mask)
    with torch.no_grad():
        token_mask = head_mask.any(-1)
        n_tokens = completion_mask.to(torch.float32).sum().clamp(min = 1.0)
        n_head = token_mask.to(torch.float32).sum().clamp(min = 1.0)
        values = torch.stack([
            token_mask.to(torch.float32).sum() / n_tokens,
            torch.where(token_mask, correction.detach(), 0.0).sum() / n_head,
            torch.where(token_mask, q_mass, 0.0).sum() / n_head,
            torch.where(token_mask, p_mass, 0.0).sum() / n_head,
        ]).tolist()
    metrics = getattr(trainer, "_metrics", None)
    if isinstance(metrics, dict):
        if "train" in metrics:
            metrics = metrics["train" if training else "eval"]
        for name, value in zip(("matched_token_frac", "correction_mean", "sampler_head_mass", "train_head_mass"), values):
            metrics.setdefault(f"score_centering/{name}", []).append(value)
    return correction
pass
RL_REPLACEMENTS["grpo_score_centering_term"] = grpo_score_centering_term


def grpo_rollout_old_fill_unscored(old_logps, new_logps):
    """Tokens vLLM could not score (NaN) take the current policy's logprob as pi_old, so their ratio is exactly 1."""
    unscored = ~torch.isfinite(old_logps)
    filled = torch.where(unscored, new_logps.detach().to(old_logps.dtype), old_logps)
    return filled, unscored
pass
RL_REPLACEMENTS["grpo_rollout_old_fill_unscored"] = grpo_rollout_old_fill_unscored


def grpo_old_logps_from_new(new_logps):
    """Valid as pi_old only when no optimizer step happened since the rollout, as TRL does."""
    return new_logps.detach()
pass
RL_REPLACEMENTS["grpo_old_logps_from_new"] = grpo_old_logps_from_new


def grpo_old_logps_store(old_logps, row_keep = None, full_rows = None):
    """Keeps the first pass's logps as pi_old for later num_iterations passes; skipped rows get NaN."""
    old_logps = old_logps.detach()
    if row_keep is None or full_rows is None or old_logps.shape[0] == full_rows:
        return old_logps
    out = old_logps.new_full((full_rows, *old_logps.shape[1:]), float("nan"))
    return out.index_copy(0, row_keep.to(out.device), old_logps)
pass
RL_REPLACEMENTS["grpo_old_logps_store"] = grpo_old_logps_store


def _grpo_positive_rate(value):
    if isinstance(value, dict):
        return any(_grpo_positive_rate(v) for v in value.values())
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def grpo_policy_is_stochastic(model):
    """True if train-mode forwards are random (dropout, LoHa/LoKr rank/module dropout, router jitter)."""
    if model is None:
        return False
    for module in model.modules():
        if isinstance(module, torch.nn.modules.dropout._DropoutNd) and _grpo_positive_rate(float(getattr(module, "p", 0.0) or 0.0)):
            return True
        for name in ("jitter_noise", "rank_dropout", "module_dropout"):
            if _grpo_positive_rate(getattr(module, name, None)):
                return True
    config = getattr(model, "config", None)
    # DBRX / MPT nest router jitter and attention dropout in sub-configs (plain dicts under remote code).
    for cfg in (
        config, getattr(config, "text_config", None),
        getattr(config, "ffn_config", None), getattr(config, "attn_config", None),
    ):
        if cfg is None:
            continue
        if isinstance(cfg, dict):
            values = cfg
        elif hasattr(cfg, "to_dict"):
            values = cfg.to_dict()
        else:
            values = dict(getattr(cfg, "__dict__", {}))
        for key, value in values.items():
            if (
                ("dropout" in key or key.endswith("pdrop") or "jitter" in key)
                and not key.startswith("classifier")
                and _grpo_positive_rate(value)
            ):
                return True
    return False
pass
RL_REPLACEMENTS["grpo_policy_is_stochastic"] = grpo_policy_is_stochastic


def grpo_policy_has_experts(model):
    """MoE policy: dropping rows can leave an expert with a None (not zero) grad, changing AdamW."""
    config = getattr(model, "config", None)
    # DBRX keeps moe_num_experts in a nested ffn_config.
    for cfg in (config, getattr(config, "text_config", None), getattr(config, "ffn_config", None)):
        if cfg is None:
            continue
        for name in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts", "num_experts_per_tok"):
            value = cfg.get(name) if isinstance(cfg, dict) else getattr(cfg, name, None)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return True
    return False
pass
RL_REPLACEMENTS["grpo_policy_has_experts"] = grpo_policy_has_experts


def grpo_policy_rows_change_experts(model, trainer = None):
    """True if dropping zero-advantage rows could change an MoE update: AdamW skips None grads but decays zero ones."""
    if not grpo_policy_has_experts(model):
        return False
    if getattr(trainer, "aux_loss_enabled", False):
        return True
    config = getattr(model, "config", None)
    for cfg in (config, getattr(config, "text_config", None)):
        if cfg is None:
            continue
        if getattr(cfg, "output_router_logits", False):
            return True
        values = cfg.to_dict() if hasattr(cfg, "to_dict") else dict(vars(cfg))
        for key, value in values.items():
            if "capacity" in key and _grpo_positive_rate(value):
                return True
    stacked = False
    for name, module in model.named_modules():
        parts = name.lower().split(".")
        leaf = parts[-1]
        parent = parts[-2] if len(parts) >= 2 else ""
        if not isinstance(module, (torch.nn.ModuleList, torch.nn.ModuleDict)):
            # Shared experts run on every token; only routed experts vouch for the layout.
            stacked = stacked or ("expert" in leaf and "shared" not in leaf)
            continue
        # PEFT lora_A / lora_B dicts under a stacked experts module are not per-expert.
        if "expert" in leaf or (isinstance(module, torch.nn.ModuleList) and "expert" in parent):
            return True
    return not stacked
pass
RL_REPLACEMENTS["grpo_policy_rows_change_experts"] = grpo_policy_rows_change_experts


def grpo_prompt_groups(input_ids, real_mask, logits_to_keep, left_pad_tokens_per_prompt):
    """Per-row (group id, prompt length, completion length) on the host; must group as build_group_layout does."""
    if not (
        torch.is_tensor(input_ids) and input_ids.dim() == 2 and input_ids.shape[0] > 0
        and torch.is_tensor(real_mask) and real_mask.shape == input_ids.shape
        and torch.is_tensor(left_pad_tokens_per_prompt) and left_pad_tokens_per_prompt.dim() == 1
        and left_pad_tokens_per_prompt.shape[0] == input_ids.shape[0]
        and isinstance(logits_to_keep, int)
    ):
        return None
    rows, L = input_ids.shape
    host = torch.cat(
        [
            input_ids.to(torch.long),
            ((L - logits_to_keep) - left_pad_tokens_per_prompt.to(input_ids.device, torch.long)).unsqueeze(1),
            real_mask.to(device = input_ids.device, dtype = torch.long),
        ],
        dim = 1,
    ).cpu()
    ids, cs, keep = host[:, :L], host[:, L], host[:, L + 1:].bool()
    n_real = keep.sum(dim = 1)
    first = torch.argmax(keep.to(torch.int8), dim = 1)
    end = first + n_real
    ar = torch.arange(L)
    if not bool((keep == ((ar >= first.unsqueeze(1)) & (ar < end.unsqueeze(1)))).all()):
        return None
    pe = torch.minimum(torch.maximum(cs, first), end)
    P_row, R_row = pe - first, end - pe
    ar_p = torch.arange(max(int(P_row.max()), 1))
    prompt_tok = ids.gather(1, (first.unsqueeze(1) + ar_p).clamp(max = L - 1))
    key = torch.cat([P_row.unsqueeze(1), torch.where(ar_p < P_row.unsqueeze(1), prompt_tok, -1)], dim = 1)
    _, gid = torch.unique(key, dim = 0, return_inverse = True)
    return gid, P_row, R_row
pass
RL_REPLACEMENTS["grpo_prompt_groups"] = grpo_prompt_groups


_GRPO_PREFIX_GROUPER_MOE_ATTRS = (
    "num_experts", "num_experts_per_tok", "num_local_experts", "n_routed_experts", "moe_intermediate_size",
)

def grpo_prefix_grouper_model_ok(model, num_generations):
    """Excludes softcap (FlexAttention skips it), SSM, and unverified MoE (may not thread prefix_seg_info)."""
    cfg = getattr(model, "config", None)
    return (
        num_generations is not None and num_generations >= 2
        and not getattr(cfg, "attn_logit_softcapping", None)
        and not any(getattr(cfg, a, None) is not None for a in ("mamba_d_ssm", "mamba_d_state", "mamba_expand"))
        and (
            getattr(model, "_unsloth_prefix_grouper_moe_ok", False)
            or not any(getattr(cfg, a, None) is not None for a in _GRPO_PREFIX_GROUPER_MOE_ATTRS)
        )
    )
pass
RL_REPLACEMENTS["grpo_prefix_grouper_model_ok"] = grpo_prefix_grouper_model_ok


def _grpo_prefix_grouper_gate():
    try:
        from unsloth.utils.prefix_grouper import tokr_threshold, min_saved
        return float(tokr_threshold()), int(min_saved())
    except Exception:
        return (
            float(os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER_TOKR", "1.3")),
            int(float(os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER_MIN_SAVED", "1024"))),
        )
pass


def _grpo_forward_cost(rows, groups):
    """(PrefixGrouper engages, forward tokens) for the kept rows, by PrefixGrouper's own reuse gate."""
    gid, P_row, R_row = groups
    gid, P_row, R_row = gid[rows], P_row[rows], R_row[rows]
    packed = int((P_row + R_row).sum())
    if gid.numel() == 0:
        return False, packed
    n = int(gid.max()) + 1
    sizes = torch.bincount(gid, minlength = n)
    present = sizes > 0
    P_g = torch.zeros(n, dtype = torch.long).scatter_reduce(0, gid, P_row, reduce = "amax")[present]
    shared = int((P_g + torch.zeros(n, dtype = torch.long).index_add(0, gid, R_row)[present]).sum())
    saved = int(((sizes[present] - 1) * P_g).sum())
    tokr, min_saved = _grpo_prefix_grouper_gate()
    use_pg = shared > 0 and packed / shared >= tokr and saved >= min_saved
    return use_pg, (shared if use_pg else packed)
pass


def grpo_zero_advantage_keep(advantages, total_rows, group_size = None, prompt_groups = None):
    """Keeps two rows where possible: every rank must join DDP's reduction, and a lone row recompiles graphs."""
    if not torch.is_tensor(advantages) or total_rows <= 0 or advantages.shape[0] != total_rows:
        return None
    zero = (advantages.detach().reshape(total_rows, -1) == 0).all(dim = 1)
    if group_size is not None and group_size >= 2 and total_rows % group_size == 0:
        zero = zero.view(-1, group_size).all(dim = 1, keepdim = True).expand(-1, group_size).reshape(-1)
    if prompt_groups is not None:
        if not bool(zero.any()):
            return None
        zero_host = zero.cpu()
        gid = prompt_groups[0]
        n_groups = int(gid.max()) + 1
        _, base_cost = _grpo_forward_cost(torch.ones(total_rows, dtype = torch.bool), prompt_groups)
        group_zero = torch.ones(n_groups, dtype = torch.bool).scatter_reduce(
            0, gid, zero_host, reduce = "amin"
        )[gid]
        chosen = None
        for candidate in (zero_host, group_zero):
            if not bool(candidate.any()):
                continue
            # Cost includes the two-row floor; refilled rows prefer a kept prompt, whose prefix PrefixGrouper shares.
            need = min(2, total_rows) - int((~candidate).sum())
            if need > 0:
                candidate = candidate.clone()
                idx = candidate.nonzero().squeeze(1)
                kept_g = torch.zeros(n_groups, dtype = torch.bool)
                kept_g[gid[~candidate]] = True
                sizes = torch.bincount(gid, minlength = n_groups)
                g = gid[idx]
                rank = (~kept_g[g]).to(torch.long) * (total_rows + 1) * n_groups + (total_rows - sizes[g]) * n_groups + g
                candidate[idx[torch.argsort(rank, stable = True)[:need]]] = False
                if not bool(candidate.any()):
                    continue
            if _grpo_forward_cost(~candidate, prompt_groups)[1] <= base_cost:
                chosen = candidate
                break
        if chosen is None:
            return None
        zero = chosen.to(zero.device)
    keep = ~zero
    n_keep = int(keep.sum().item())
    if n_keep < min(2, total_rows):
        keep = keep.clone()
        keep[zero.nonzero().squeeze(1)[: min(2, total_rows) - n_keep]] = True
        n_keep = min(2, total_rows)
    if n_keep == total_rows:
        return None
    return keep.nonzero().squeeze(1)
pass
RL_REPLACEMENTS["grpo_zero_advantage_keep"] = grpo_zero_advantage_keep


def grpo_zero_advantage_expand(keep, total_rows, value, fill):
    if not torch.is_tensor(value) or value.dim() == 0 or value.shape[0] != keep.numel():
        return value
    full = torch.full((total_rows, *value.shape[1:]), fill, dtype = value.dtype, device = value.device)
    return full.index_copy(0, keep.to(value.device), value)
pass
RL_REPLACEMENTS["grpo_zero_advantage_expand"] = grpo_zero_advantage_expand


def grpo_no_signal(trainer, advantages):
    """Every answer got the same reward: loss and gradients are 0. Not in a run's first steps, which other code measures."""
    state = getattr(trainer, "state", None)
    step = getattr(state, "global_step", 0)
    return (
        torch.is_grad_enabled() and torch.is_tensor(advantages)
        and os.environ.get("UNSLOTH_GRPO_EQUAL_REWARDS_NO_BACKWARD", "1") != "0"
        and step - getattr(state, "_unsloth_grpo_first_step", step) >= 3
        and bool((advantages == 0).all())
    )
pass


def grpo_pictures_reach_every_weight(model, optimizer):
    """Only LoRA, none on audio. A weight without optimizer state never got a gradient (LLaVA's last vision layer)."""
    state = getattr(optimizer, "state", None) or {}
    trained = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    return bool(trained) and all("lora_" in n and "audio" not in n and state.get(p) for n, p in trained)
pass


def grpo_zero_gradient_loss(model, lm_head, lm_head_bias, input_ids, pictures = False):
    """0 whose backward gives zeros, not None, to each weight a policy forward trains: AdamW still decays them."""
    if pictures:
        return sum((torch.nan_to_num(p) * 0.0).sum().float().to(input_ids.device) for p in model.parameters() if p.requires_grad)
    ids = input_ids[:1, :3].repeat(2, 1)   # two rows, as in every other policy forward: one row compiles new graphs
    if getattr(model, "_unsloth_seq_packing_grad_ok", None) is True:
        out = model(
            input_ids = ids.reshape(1, -1), position_ids = torch.arange(ids.shape[1], device = ids.device).repeat(2)[None],
            packed_seq_lengths = torch.tensor([ids.shape[1]] * 2, device = ids.device), use_cache = False,
        ).logits
    else:
        out = model(input_ids = ids, attention_mask = torch.ones_like(ids)).logits
    zero = (torch.nan_to_num(out.float()) * 0.0).sum()
    for p in (lm_head, lm_head_bias):
        if p is not None and p.requires_grad:
            # Empty slice: dense zero grads with no float32 copy of the vocab-sized weight.
            zero = zero + p[:0].sum(dtype = torch.float32).to(zero.device)
    return zero
pass


def grpo_rollout_as_old_ratio_metrics(coef_1, mask, log_ratio = None):
    """log_ratio is the unclamped new - rollout (verl's KL metrics use it raw); coef_1 is clamped to +-20 in log space."""
    if coef_1 is None or coef_1.shape != mask.shape:
        return None, None
    with torch.no_grad():
        keep = mask.to(torch.bool)
        ratio = coef_1.detach().to(torch.float32)
        if log_ratio is not None and log_ratio.shape == mask.shape:
            log_ratio = torch.nan_to_num(log_ratio.detach().to(torch.float32), nan = 0.0, posinf = 670.0, neginf = -670.0)
        else:
            log_ratio = torch.nan_to_num(torch.log(ratio), nan = 0.0, posinf = 670.0, neginf = -670.0)
        # where, not * mask: an overflowed ratio (inf) on a padded column would leave inf * 0 = nan.
        zero = torch.zeros_like(ratio)
        return torch.where(keep, log_ratio.abs(), zero), torch.where(keep, ratio, zero)
pass
RL_REPLACEMENTS["grpo_rollout_as_old_ratio_metrics"] = grpo_rollout_as_old_ratio_metrics


# Calls per route: fused op, log-prob op as the head is over budget, log-prob op after an OOM.
GRPO_FUSED_ROUTE_STATS = {"fused": 0, "head_budget": 0, "oom": 0}
# Off by default: the fused op's float32 head accumulator costs 4 V H bytes and can be slower.
GRPO_FUSED_TRAINABLE_HEAD = os.environ.get("UNSLOTH_GRPO_FUSED_TRAINABLE_HEAD", "0") == "1"
# Off by default: without an entropy bonus, a frozen head gains nothing from the fused op.
GRPO_FUSED_WITHOUT_ENTROPY = os.environ.get("UNSLOTH_GRPO_FUSED_WITHOUT_ENTROPY", "0") == "1"


def grpo_fused_route_ok(kwargs, entropy_mask_on = False, rollout_logps_as_old = False, support_kwargs = None,
                        pixel_values = None, zero3_head = None, lm_head = None, fp16_unscaled = False,
                        entropy_bonus_on = True):
    """True only when each token's loss is a closed form of its own log-prob; unscaled fp16 grads would be subnormal."""
    from unsloth_zoo.fused_losses import fused_grpo as _fused_grpo
    return bool(
        _fused_grpo.GRPO_FWD_GRAD
        and kwargs.get("loss_type", "grpo") in _fused_grpo._KIND
        and kwargs.get("importance_sampling_level", "token") == "token"
        and kwargs.get("off_policy_mask_threshold", None) is None
        and kwargs.get("entropy_mask", None) is None
        and kwargs.get("rollout_rs", None) is None
        and kwargs.get("kl_cap", "clamp") == "clamp"
        and not kwargs.get("sampler_kl_coef", 0.0)
        and not entropy_mask_on
        and not rollout_logps_as_old
        and not support_kwargs
        and zero3_head is None
        and not fp16_unscaled
        and (lm_head is None or not lm_head.requires_grad or GRPO_FUSED_TRAINABLE_HEAD)
        and (entropy_bonus_on or GRPO_FUSED_WITHOUT_ENTROPY or (lm_head is not None and lm_head.requires_grad))
        and os.environ.get("UNSLOTH_GRPO_LOGPROB_RECOMPUTE", "0") != "1"
        and not grpo_scorer_keeps_logits(support_kwargs, lm_head = lm_head)
    )
pass
RL_REPLACEMENTS["grpo_fused_route_ok"] = grpo_fused_route_ok


def grpo_fused_head_fits(lm_head, budget_fraction = None):
    """A trainable half head needs a float32 [V, H] accumulator plus its half gradient: 6 V H extra bytes."""
    if not (torch.is_grad_enabled() and lm_head.requires_grad):
        return True
    device = lm_head.device
    if device.type == "cpu":
        return True
    if device.type != "cuda":
        return False
    from unsloth_zoo.fused_losses import fused_grpo as _fused_grpo
    half = lm_head.dtype in (torch.float16, torch.bfloat16)
    extra = lm_head.numel() * lm_head.element_size() * (3 if half and _fused_grpo.GRPO_FP32_HEAD_GRAD else 1)
    if budget_fraction is None:
        budget_fraction = float(os.environ.get("UNSLOTH_GRPO_FUSED_HEAD_BUDGET", "0.5"))
    from unsloth_zoo.memory_budget import cuda_reusable_bytes
    free, _ = cuda_reusable_bytes(device, windows_limit = True)
    return extra <= budget_fraction * free
pass
RL_REPLACEMENTS["grpo_fused_head_fits"] = grpo_fused_head_fits


def grpo_fused_token_weights(mask, loss_kwargs):
    """Per-token weights w with sum(w * loss_i) == grpo_compute_loss's normalised loss."""
    from unsloth_zoo.fused_losses.fused_grpo import grpo_loss_token_weights
    return grpo_loss_token_weights(mask, loss_kwargs)
pass
RL_REPLACEMENTS["grpo_fused_token_weights"] = grpo_fused_token_weights


class _GRPOFusedUpstream(torch.autograd.Function):
    """Backward uses the mixed precision scale and ignores grad_output unless DeepSpeed's upstream_scale is set."""
    @staticmethod
    def forward(ctx, loss, scaling, upstream_scale):
        ctx.scaling, ctx.upstream_scale = scaling, upstream_scale
        return loss.clone()

    @staticmethod
    def backward(ctx, grad_output):
        grad = torch.full_like(grad_output, 1.0) * ctx.scaling
        if ctx.upstream_scale is not None:
            grad = grad * (grad_output * ctx.upstream_scale)
        return grad, None, None
pass


def _grpo_max_rows_per_chunk():
    """Cap on logits rows per chunk, as on the log-prob route (0 = automatic)."""
    rows = os.environ.get("UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK", "0").strip()
    return int(rows) if rows.isdigit() else 0


def grpo_fused_policy_loss(
    items, lm_head, lm_head_bias, total_rows, width,
    old_logps, ref_logps, sampling_per_token_logps, completion_input_ids, completion_mask, advantages,
    beta, scaler, loss_kwargs, upstream_scale = None, entropy_weights = None,
    temperature = 1.0, logit_scale_multiply = 0.0, logit_scale_divide = 0.0, logit_softcapping = 0.0,
    return_entropies = False,
):
    """items: (hidden [N, H], targets [N], slot [N]); slot = row * width + column, total_rows * width if outside."""
    from unsloth_zoo.fused_losses.fused_grpo import fused_linear_grpo_loss
    device = lm_head.device
    # A single block is reused uncopied: the fused op and the log-prob fallback only read hidden.
    cat = lambda xs: xs[0].contiguous() if len(xs) == 1 else torch.cat(xs)  # noqa: E731
    hidden = cat([x[0].reshape(-1, x[0].shape[-1]) for x in items])
    targets = cat([x[1].reshape(-1).to(device) for x in items])
    slots = cat([x[2].reshape(-1).to(device) for x in items])
    B, W = total_rows, width
    mask = completion_mask.to(device)

    def gather(grid, dtype = torch.float32):
        flat = grid.to(device = device, dtype = dtype).reshape(-1)
        return torch.cat([flat, flat.new_zeros(1)]).index_select(0, slots).unsqueeze(0)

    adv = advantages.to(device = device, dtype = torch.float32)
    adv = adv.reshape(B, 1).expand(B, W) if adv.numel() == B else adv.reshape(B, W)
    importance_sampling_ratio = None
    if loss_kwargs.get("use_vllm", False) and sampling_per_token_logps is not None \
            and loss_kwargs.get("vllm_importance_sampling_correction", False):
        # The ratio is pi_old / pi_vllm, constant in the policy, so no grad is needed.
        with torch.no_grad():
            importance_sampling_ratio = grpo_compute_loss(
                ref_logps, old_logps, old_logps, sampling_per_token_logps, completion_input_ids, completion_mask,
                beta, advantages, **loss_kwargs,
            )[4]
        importance_sampling_ratio = gather(importance_sampling_ratio)
    token_weights = gather(grpo_fused_token_weights(mask, loss_kwargs))
    scaling = scaler.get_scale() if scaler is not None else 1.0
    loss, logps, entropies = fused_linear_grpo_loss(
        hidden.unsqueeze(0), lm_head, targets.unsqueeze(0),
        mask = gather(mask, torch.bool), advantages = gather(adv),
        old_logps = gather(old_logps) if old_logps is not None else None,
        loss_type = loss_kwargs.get("loss_type", "grpo"), bias = lm_head_bias,
        ref_logps = gather(ref_logps) if beta != 0.0 else None, beta = float(beta),
        use_bias_correction_kl = bool(loss_kwargs.get("use_bias_correction_kl", False)),
        epsilon_low = loss_kwargs.get("epsilon_low", 0.2), epsilon_high = loss_kwargs.get("epsilon_high", 0.2),
        delta = loss_kwargs.get("delta", None),
        sapo_temperature_pos = loss_kwargs.get("sapo_temperature_pos", None) or 1.0,
        sapo_temperature_neg = loss_kwargs.get("sapo_temperature_neg", None) or 1.05,
        importance_sampling_ratio = importance_sampling_ratio,
        temperature = temperature, logit_scale_multiply = logit_scale_multiply,
        logit_scale_divide = logit_scale_divide, logit_softcapping = logit_softcapping,
        scaling = scaling, token_weights = token_weights, rows_per_chunk = -_grpo_max_rows_per_chunk(),
        entropy_weights = gather(entropy_weights) if entropy_weights is not None else None,
        return_entropy = entropy_weights is not None,
    )
    loss = _GRPOFusedUpstream.apply(loss, scaling, upstream_scale)
    new_logprobs = torch.zeros(B * W + 1, device = device, dtype = torch.float32).index_put(
        (slots,), logps[0],
    )[:-1].view(B, W).to(completion_mask.device)  # metrics on the inputs' device (lm_head may sit elsewhere)
    new_entropies = None
    if return_entropies and entropy_weights is not None and entropies is not None:
        new_entropies = torch.zeros(B * W + 1, device = device, dtype = torch.float32).index_put(
            (slots,), entropies[0].detach().to(torch.float32),
        )[:-1].view(B, W).to(completion_mask.device)
    with torch.no_grad():
        _, completion_length, mean_kl, delta, flat_is_ratio, coef_1, _ = grpo_compute_loss(
            ref_logps, new_logprobs, old_logps, sampling_per_token_logps, completion_input_ids, completion_mask,
            beta, advantages, **loss_kwargs,
        )
    if sampling_per_token_logps is None:
        delta = flat_is_ratio = None
    GRPO_FUSED_ROUTE_STATS["fused"] += 1
    if return_entropies:
        return loss, completion_length, mean_kl, delta, flat_is_ratio, coef_1, new_logprobs, new_entropies
    return loss, completion_length, mean_kl, delta, flat_is_ratio, coef_1, new_logprobs
pass
RL_REPLACEMENTS["grpo_fused_policy_loss"] = grpo_fused_policy_loss


def grpo_nonzero_static(mask, count):
    """mask.nonzero() with a host-known count, so no device-to-host read; falls back to nonzero."""
    nonzero_static = getattr(torch, "nonzero_static", None)
    if nonzero_static is not None:
        try:
            return nonzero_static(mask, size = int(count))
        except (RuntimeError, NotImplementedError):
            pass
    return mask.nonzero(as_tuple = False)
pass


def grpo_host_lengths_to_device(lengths, device):
    """Pinned non_blocking copy; host ints stay on `_unsloth_lengths_tuple` so packing helpers need no read back."""
    host = torch.tensor(lengths, dtype = torch.int32)
    if torch.device(device).type == "cpu":
        out = host
    else:
        try:
            out = host.pin_memory().to(device, non_blocking = True)
        except RuntimeError:
            out = host.to(device)
    out._unsloth_lengths_tuple = tuple(int(n) for n in lengths)
    return out
pass


def grpo_packing_bins(lengths, cap, padded = False):
    """Contiguous (lo, hi) row ranges of at most `cap` tokens each; None when one row alone does not fit."""
    limit = int(cap)
    bins, lo, total, rows, longest = [], 0, 0, 0, 0
    for i, n in enumerate(lengths):
        n = int(n)
        if n > limit:
            return None
        if padded:
            cost = (rows + (n > 0)) * max(longest, n)
        else:
            cost = total + n
        if cost > limit and i > lo:
            bins.append((lo, i))
            lo, total, rows, longest = i, 0, 0, 0
        total += n
        rows += n > 0
        longest = max(longest, n)
    if lo < len(lengths):
        bins.append((lo, len(lengths)))
    return bins
pass


def grpo_packing_reference_forward(model, **inputs):
    """One row alone through Unsloth's uncompiled forward if available, else the model."""
    forward = getattr(sys.modules.get("unsloth.utils.packing"), "packing_reference_forward", None)
    return model(**inputs) if forward is None else forward(model, **inputs)
pass


def grpo_first_packed_batch_diff(model, rows, targets, row_logps):
    """Largest log-prob difference, packed vs rows alone, uncompiled; None when Unsloth cannot run it."""
    diff = getattr(sys.modules.get("unsloth.utils.packing"), "first_packed_batch_diff", None)
    return None if diff is None else diff(model, rows(), targets, row_logps)
pass


def grpo_packing_forward_tokens(lengths, bins, padded = False):
    """Tokens of the largest packed forward; padded=True counts documents times the longest one."""
    largest = 0
    for lo, hi in bins:
        part = [int(n) for n in lengths[lo:hi] if int(n) > 0]
        if part:
            largest = max(largest, len(part) * max(part) if padded else sum(part))
    return largest
pass


def grpo_packing_multirow_counts(completion_counts, bins):
    """Zeroes rows of single-row bins: a re-verify must pick rows that share a packed forward."""
    if bins is None or len(bins) <= 1:
        return completion_counts
    counts = [0] * len(completion_counts)
    for lo, hi in bins:
        if hi - lo >= 2:
            counts[lo:hi] = completion_counts[lo:hi]
    return counts
pass


GRPO_PACKING_REVERIFY_ROWS = 3


def grpo_packing_verify_rows(lengths, completion_counts, trusted, limit = GRPO_PACKING_REVERIFY_ROWS, model = None):
    """Rows to score alone; the last scored row is always picked, since any cross-document leak reaches it."""
    import os
    rows = [i for i, (n, c) in enumerate(zip(lengths, completion_counts)) if n >= 2 and c > 0]
    if (not trusted) or limit is None or limit <= 0 or len(rows) <= limit \
            or os.environ.get("UNSLOTH_GRPO_SEQ_PACKING_VERIFY", "0") == "1" \
            or (model is not None and grpo_packing_rope_switch(model) is not None):
        return [i for i, n in enumerate(lengths) if n >= 2]
    pick = [rows[-1]]
    for i in (max(rows, key = lambda r: lengths[r]), max(rows, key = lambda r: completion_counts[r])):
        if i not in pick:
            pick.append(i)
    for i in sorted(rows, key = lambda r: -completion_counts[r]):
        if len(pick) >= limit:
            break
        if i not in pick:
            pick.append(i)
    return sorted(pick)
pass


def grpo_packing_rope_switch(model):
    """Length where the model's RoPE changes its frequencies (LongRoPE, dynamic NTK), else None."""
    config = getattr(model, "config", None)
    if hasattr(config, "get_text_config"):
        try:
            config = config.get_text_config()
        except Exception:
            pass
    scalings = []
    for scaling in (getattr(config, "rope_scaling", None), getattr(config, "rope_parameters", None)):
        if isinstance(scaling, dict):
            # transformers 5 can key rope_parameters by layer type
            scalings.append(scaling)
            scalings.extend(v for v in scaling.values() if isinstance(v, dict))
    for scaling in scalings:
        if str(scaling.get("rope_type", scaling.get("type", ""))).lower() in ("longrope", "su", "dynamic"):
            switch = scaling.get("original_max_position_embeddings", None) or getattr(
                config, "original_max_position_embeddings", None,
            ) or getattr(config, "max_position_embeddings", None)
            return int(switch) if switch else None
    return None
pass


def grpo_packing_trusted_bound(model, value):
    """Trusted token bound after a verify at `value`; never widens across a RoPE frequency switch."""
    import os
    value = int(value)
    # UNSLOTH_GRPO_SEQ_PACKING_VERIFY_GROWTH=1 trusts only the exact verified shape.
    try:
        growth = float(os.environ.get("UNSLOTH_GRPO_SEQ_PACKING_VERIFY_GROWTH", "2"))
    except ValueError:
        growth = 2.0
    if not growth > 1:
        return value
    switch = grpo_packing_rope_switch(model)
    if switch is None:
        return int(growth * value)
    return min(int(growth * value), switch) if value <= switch else value
pass


def grpo_accumulated_loss(
    trainer,
    input_ids,
    attention_mask,
    logits_to_keep,
    completion_mask,
    advantages,
    old_logps,
    ref_logps,
    n_chunks = -1,
    tool_mask = None,
    **kwargs,
):
    # All Unsloth Zoo code licensed under AGPL3
    # Body-local import so the copy inlined into the generated trainer cache resolves.
    try:
        from unsloth_zoo.rl_replacements import _warn_unsupported_grpo_options
        _warn_unsupported_grpo_options(trainer)
    except Exception:
        pass
    if not getattr(trainer, "_unsloth_grpo_penalty_warned", False):
        try:
            from unsloth_zoo.rl_replacements import grpo_warn_unreplayed_penalties
            grpo_warn_unreplayed_penalties(trainer)
        except Exception:
            pass
    if not getattr(trainer, "_unsloth_grpo_fp8_kv_warned", False):
        try:
            from unsloth_zoo.rl_replacements import grpo_warn_fp8_kv_cache_without_is
            grpo_warn_fp8_kv_cache_without_is(trainer)
        except Exception:
            pass

    # Body-local: this source is copied into the generated trainer without its imports.
    from unsloth_zoo.rl_replacements import (
        grpo_shared_vision_inputs as _grpo_get_vision_inputs,
        grpo_vision_chunks as _grpo_vision_chunks,
        grpo_chunked_hidden_states_logprobs as chunked_hidden_states_selective_log_softmax,
        chunked_selective_log_softmax,
        grpo_rollout_logps_as_old,
        grpo_rollout_as_old_ratio_metrics,
        grpo_rollout_old_fill_unscored,
        grpo_score_centering_term,
        grpo_score_centering_k,
        grpo_trainer_setting,
    )
    if os.environ.get("UNSLOTH_GRPO_LOGPROB_RECOMPUTE", "0") == "1":
        from unsloth_zoo.rl_replacements import (
            chunked_hidden_states_selective_log_softmax_recompute as chunked_hidden_states_selective_log_softmax,
        )
    _entropy_quantile = grpo_trainer_setting(trainer, "top_entropy_quantile", 1.0)
    _entropy_mask_on = (
        _entropy_quantile is not None and _entropy_quantile < 1.0
        and hasattr(trainer, "get_high_entropy_mask")
    )
    _entropy_coef = float(getattr(trainer, "entropy_coef", getattr(trainer.args, "entropy_coef", 0.0)) or 0.0)
    _adaptive_entropy = bool(grpo_trainer_setting(trainer, "use_adaptive_entropy", False)) and hasattr(trainer.args, "entropy_target")
    if _adaptive_entropy:
        from unsloth_zoo.rl_replacements import grpo_adaptive_entropy_coef as _grpo_adaptive_entropy_coef
        _entropy_coef = _grpo_adaptive_entropy_coef(trainer)
    _entropy_bonus_on = _entropy_coef != 0.0 or _adaptive_entropy
    _need_entropy = _entropy_mask_on or _entropy_bonus_on
    if _need_entropy:
        from unsloth_zoo.rl_replacements import (
            chunked_hidden_states_selective_log_softmax_recompute as _entropy_log_softmax,
            UnslothGRPOEntropyBonus as _UnslothGRPOEntropyBonus,
            grpo_entropy_bonus_weights as _grpo_entropy_bonus_weights,
            grpo_high_entropy_mask as _grpo_high_entropy_mask,
        )
    vision_inputs = _grpo_get_vision_inputs(kwargs)
    pixel_values = vision_inputs.get('pixel_values', None)
    image_grid_thw = vision_inputs.get('image_grid_thw', None)
    video_grid_thw = vision_inputs.get('video_grid_thw', None)
    if pixel_values is None:
        # Sentinel: video rows must take the vision path, as left and sequence packing move M-RoPE positions.
        pixel_values = vision_inputs.get('pixel_values_videos', None)
    # unsloth 2026.9.4 greps this source for "num_images", else raises "Please upgrade unsloth_zoo".
    num_images = vision_inputs.get('num_images', None)
    # Transformers 5.x requires these ids for some vision models.
    token_type_ids = vision_inputs.get('token_type_ids', None)
    mm_token_type_ids = vision_inputs.get('mm_token_type_ids', None)
    if mm_token_type_ids is not None or image_grid_thw is not None or video_grid_thw is not None:
        mm_token_type_ids = _unsloth_fix_mm_token_type_ids(
            trainer.processing_class, input_ids, mm_token_type_ids
        )
        vision_inputs['mm_token_type_ids'] = mm_token_type_ids
    # Set by unsloth when UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD=1 skipped the old-policy forward.
    _rollout_logps_as_old = bool(kwargs.pop("rollout_logps_as_old", False))
    _old_from_new = bool(kwargs.pop("old_logps_from_new", False)) and old_logps is None and not _rollout_logps_as_old
    _store_old = bool(kwargs.pop("store_old_logps", False)) and _old_from_new
    _row_keep = None
    _no_signal = False
    if torch.is_grad_enabled() and getattr(trainer, "state", None) is not None:
        # The state is new in each train(), so a resumed run counts its own steps.
        vars(trainer.state).setdefault("_unsloth_grpo_first_step", getattr(trainer.state, "global_step", 0))
    # StableReinforce sampler KL: an explicit kwarg wins over the config field; 0 is off.
    _sampler_kl_coef = kwargs.get("sampler_kl_coef", None)
    if _sampler_kl_coef is None:
        _sampler_kl_coef = getattr(trainer.args, "unsloth_sampler_kl_coef", 0.0)
    _sampler_kl_coef = float(_sampler_kl_coef or 0.0)
    _sampler_kl_estimator = kwargs.get("sampler_kl_estimator", None) or getattr(trainer.args, "unsloth_sampler_kl_estimator", None) or "k1"
    if _sampler_kl_estimator not in ("k1", "k3"):
        raise ValueError(f"Unsloth: sampler_kl_estimator must be 'k1' or 'k3', not {_sampler_kl_estimator!r}.")
    if not (0.0 <= _sampler_kl_coef < float("inf")):
        raise ValueError(f"Unsloth: sampler_kl_coef must be a finite float >= 0, not {_sampler_kl_coef!r}.")
    kwargs["sampler_kl_coef"] = _sampler_kl_coef
    kwargs["sampler_kl_estimator"] = _sampler_kl_estimator
    # TRL defaults the correction flag to True without vLLM too, but only applies the ratio with use_vllm.
    _sampling_logps_used = (
        (getattr(trainer, "use_vllm", False) and getattr(trainer, "vllm_importance_sampling_correction", False))
        or grpo_trainer_setting(trainer, "off_policy_mask_threshold") is not None
        or _rollout_logps_as_old
        or _sampler_kl_coef != 0.0
    )
    sampling_per_token_logps = kwargs.get("sampling_per_token_logps", None) if _sampling_logps_used else None
    temperature = kwargs.get("temperature", 1.0)
    logit_scale_multiply = kwargs.get("logit_scale_multiply", 0.0)
    logit_scale_divide   = kwargs.get("logit_scale_divide", 0.0)
    logit_softcapping    = kwargs.get("logit_softcapping", 0.0)
    prev_max_left_pad    = kwargs.get("max_left_pad", 0)

    _ = kwargs.pop("sampling_per_token_logps", None)
    kwargs["vllm_importance_sampling_cap"] = grpo_trainer_setting(trainer, "vllm_importance_sampling_cap")
    # Older TRL lacks this arg; token_truncate is its legacy clamp(max=cap) behavior.
    kwargs["vllm_importance_sampling_mode"] = grpo_trainer_setting(trainer, "vllm_importance_sampling_mode") or "token_truncate"
    # Opt-in for TRL versions without the field or the geometric modes.
    if os.environ.get("UNSLOTH_GRPO_VLLM_IS_MODE", ""):
        kwargs["vllm_importance_sampling_mode"] = os.environ["UNSLOTH_GRPO_VLLM_IS_MODE"]
    # Like TRL, only check the mode where it is used: with the correction off it stays a no-op.
    if getattr(trainer, "use_vllm", False) and getattr(trainer, "vllm_importance_sampling_correction", False) and kwargs["vllm_importance_sampling_mode"] not in (
        "token_truncate", "token_mask", "sequence_truncate", "sequence_mask", "geometric_truncate", "geometric_mask",
    ):
        raise ValueError(f"Unsloth: unknown vLLM importance sampling mode {kwargs['vllm_importance_sampling_mode']}.")
    # TRL validates this in __init__, before the env override: get_gamma_weights sums a per-token log ratio.
    if (
        kwargs.get("loss_type", getattr(trainer, "loss_type", None)) == "vespo"
        and getattr(trainer, "use_vllm", False)
        and getattr(trainer, "vllm_importance_sampling_correction", False)
        and kwargs["vllm_importance_sampling_mode"] not in ("token_truncate", "token_mask")
    ):
        raise ValueError(
            "Unsloth: VESPO loss requires vllm_importance_sampling_mode to be 'token_truncate' or 'token_mask'. "
            f"Got: {kwargs['vllm_importance_sampling_mode']}."
        )
    kwargs["vllm_importance_sampling_clip_min"] = grpo_trainer_setting(trainer, "vllm_importance_sampling_clip_min")
    kwargs["vllm_importance_sampling_clip_max"] = grpo_trainer_setting(trainer, "vllm_importance_sampling_clip_max")
    kwargs["get_sapo_token_loss"] = trainer.get_sapo_token_loss if hasattr(trainer, "get_sapo_token_loss") else None
    kwargs["sapo_temperature_pos"] = trainer.args.sapo_temperature_pos if hasattr(trainer.args, "sapo_temperature_pos") else None
    kwargs["sapo_temperature_neg"] = trainer.args.sapo_temperature_neg if hasattr(trainer.args, "sapo_temperature_neg") else None
    kwargs["get_gamma_weights"] = trainer.get_gamma_weights if hasattr(trainer, "get_gamma_weights") else None
    kwargs["vespo_k_pos"] = trainer.args.vespo_k_pos if hasattr(trainer.args, "vespo_k_pos") else 2.0
    kwargs["vespo_k_neg"] = trainer.args.vespo_k_neg if hasattr(trainer.args, "vespo_k_neg") else 3.0
    kwargs["vespo_lambda_pos"] = trainer.args.vespo_lambda_pos if hasattr(trainer.args, "vespo_lambda_pos") else 3.0
    kwargs["vespo_lambda_neg"] = trainer.args.vespo_lambda_neg if hasattr(trainer.args, "vespo_lambda_neg") else 2.0
    off_policy_mask_threshold = grpo_trainer_setting(trainer, "off_policy_mask_threshold")
    kwargs["off_policy_mask_threshold"] = off_policy_mask_threshold
    # TRL 0.27.1 renamed a get_off_policy_mask argument (trl#4857): cache one adapter, new closures recompile.
    _off_policy_mask_fn = trainer.get_off_policy_mask if hasattr(trainer, "get_off_policy_mask") else None
    if _off_policy_mask_fn is None or off_policy_mask_threshold is None:
        kwargs["get_off_policy_mask"] = None
    else:
        _adapter = getattr(trainer, "_unsloth_off_policy_mask_adapter", None)
        # Compare with !=, not `is not`: each access returns a fresh bound method, which would force recompiles.
        if getattr(_adapter, "_unsloth_wrapped", None) != _off_policy_mask_fn:
            import inspect as _inspect
            try:
                _params = _inspect.signature(_off_policy_mask_fn).parameters
            except (TypeError, ValueError):
                _params = {}
            if "old_per_token_logps" in _params and "sampling_per_token_logps" not in _params:
                # TRL 0.27.0 named the mismatch-logprobs parameter old_per_token_logps.
                def _adapter(advantages, per_token_logps, sampling_per_token_logps, mask, off_policy_threshold):
                    return _off_policy_mask_fn(
                        advantages=advantages,
                        per_token_logps=per_token_logps,
                        old_per_token_logps=sampling_per_token_logps,
                        mask=mask,
                        off_policy_threshold=off_policy_threshold,
                    )
            else:
                def _adapter(advantages, per_token_logps, sampling_per_token_logps, mask, off_policy_threshold):
                    return _off_policy_mask_fn(
                        advantages=advantages,
                        per_token_logps=per_token_logps,
                        sampling_per_token_logps=sampling_per_token_logps,
                        mask=mask,
                        off_policy_threshold=off_policy_threshold,
                    )
            _adapter._unsloth_wrapped = _off_policy_mask_fn
            trainer._unsloth_off_policy_mask_adapter = _adapter
        kwargs["get_off_policy_mask"] = _adapter
    # Read inside the compiled loss to gate the IS ratio, which the off-policy mask must not gate.
    kwargs["vllm_importance_sampling_correction"] = getattr(trainer, "vllm_importance_sampling_correction", False)
    # Older TRL has no such field and False is correct there.
    kwargs["use_bias_correction_kl"] = getattr(trainer.args, "use_bias_correction_kl", False)
    kwargs["use_vllm"] = trainer.use_vllm
    # Eval batches are not split or accumulated, so keep the full count.
    _training = getattr(getattr(trainer, "model", None), "training", True)
    kwargs["steps_per_generation"] = getattr(trainer.args, "steps_per_generation", None) if _training else None
    # Generated trainers still pass unsloth_num_chunks; nothing downstream reads it.
    try:
        from unsloth_zoo.rl_replacements import _warn_deprecated_n_chunks
        _warn_deprecated_n_chunks(n_chunks)
    except Exception:
        pass

    if kwargs["vllm_importance_sampling_clip_max"] is None and kwargs["vllm_importance_sampling_cap"] is not None:
        kwargs["vllm_importance_sampling_clip_min"] = 0
        kwargs["vllm_importance_sampling_clip_max"] = kwargs["vllm_importance_sampling_cap"]
    # "lower_upper" (either side may be empty), e.g. "0.999_1.001".
    _is_clip_env = os.environ.get("UNSLOTH_GRPO_VLLM_IS_CLIP", "")
    if _is_clip_env:
        from unsloth_zoo.rl_replacements import grpo_parse_is_clip as _grpo_parse_is_clip
        kwargs["vllm_importance_sampling_clip_min"], kwargs["vllm_importance_sampling_clip_max"] = _grpo_parse_is_clip(
            _is_clip_env, kwargs["vllm_importance_sampling_mode"],
        )
    _kl_cap = os.environ.get("UNSLOTH_GRPO_KL_CAP", "clamp").strip().lower() or "clamp"
    if _kl_cap not in ("clamp", "linear", "none"):
        raise ValueError(f"Unsloth: UNSLOTH_GRPO_KL_CAP must be 'clamp', 'linear' or 'none', not {_kl_cap!r}.")
    kwargs["kl_cap"] = _kl_cap
    # verl rollout_rs rejection, applied with the vLLM IS ratio.
    from unsloth_zoo.rl_replacements import grpo_parse_rollout_rs as _grpo_parse_rollout_rs
    _rollout_rs = _grpo_parse_rollout_rs(
        os.environ.get("UNSLOTH_GRPO_ROLLOUT_RS", ""), os.environ.get("UNSLOTH_GRPO_ROLLOUT_RS_THRESHOLD", ""),
    )
    if _rollout_rs is not None:
        kwargs["rollout_rs"] = _rollout_rs
    _rs_retained = False
    _rs_fixed_keep = None
    # grpo_compute_loss rejects only with the vLLM IS correction on, or rollout logprobs as pi_old.
    if _rollout_rs is not None and (
        (kwargs["use_vllm"] and kwargs["vllm_importance_sampling_correction"]) or _rollout_logps_as_old
    ):
        from unsloth_zoo.rl_replacements import grpo_parse_rollout_rs_normalize as _grpo_parse_rollout_rs_normalize
        _rs_retained = _grpo_parse_rollout_rs_normalize(os.environ.get("UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE", "")) == "retained"
    if _rs_retained:
        if kwargs.get("sample_weight", None) is not None:
            raise ValueError("Unsloth: UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE=retained cannot combine with GRPO sample weights, which fix the normaliser at generation.")
        # grpo / sapo / bnpo: counted per row or micro-batch inside grpo_compute_loss.
        kwargs["rollout_rs_retained"] = True
        if _training and kwargs.get("loss_type", "grpo") in ("cispo", "dapo", "vespo"):
            # The generation batch's retained count over every process.
            from unsloth_zoo.rl_replacements import grpo_rollout_rs_retained_items as _grpo_rollout_rs_retained_items
            kwargs["num_items_in_batch"] = _grpo_rollout_rs_retained_items(trainer, _rollout_rs)
            _rs_fixed_keep = getattr(old_logps, "_unsloth_rollout_rs_keep", None)
            if _rs_fixed_keep is None:
                raise ValueError("Unsloth: UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE=retained cannot find this micro-batch among the buffered generation batch.")
    # =1 also forwards zero-advantage rows; =0 logs none.
    _rollout_metrics_env = os.environ.get("UNSLOTH_GRPO_ROLLOUT_METRICS", "").strip().lower()
    _rollout_metrics_all_rows = _rollout_metrics_env in ("1", "true", "yes", "on")
    _rollout_metrics_on = _rollout_metrics_all_rows or (
        _rollout_metrics_env == "" and isinstance(getattr(trainer, "_metrics", None), dict)
    )

    if not hasattr(trainer, '_autocast_dtype'):
        # "no" is float32 training (a T4 / V100 without bfloat16): autocasting it to bfloat16 raises there.
        _mixed_precision = os.environ.get('ACCELERATE_MIXED_PRECISION', 'fp16')
        trainer._autocast_dtype = None if _mixed_precision == 'no' else (torch.float16 if _mixed_precision == 'fp16' else torch.bfloat16)
        if os.environ.get('UNSLOTH_FORCE_FLOAT32', '0') == '1': trainer._autocast_dtype = None
    pass
    # Restored in `finally`: an OOM or interrupt must not leave later forwards returning hidden states.
    _manual_ddp_token = None
    _unsloth_prior_hidden_states = os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES")
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1"
    try:
        output_embeddings = trainer.model.get_output_embeddings()
        # A packed GGUF head gives a PackedHeadWeight here, which is scored without decoding all of it.
        _head_weight = getattr(output_embeddings, "unsloth_scoring_weight", lambda: output_embeddings.weight)
        lm_head = _head_weight()
        lm_head_bias = getattr(output_embeddings, "bias", None)
        # ZeRO-3 released the head after the forward: score with one gathered copy per call.
        _zero3_head = None
        from unsloth_zoo.fused_losses.cross_entropy_loss import unsloth_zero3_partitioned, unsloth_zero3_gathered
        if unsloth_zero3_partitioned(lm_head) or unsloth_zero3_partitioned(lm_head_bias):
            _zero3_head = (unsloth_zero3_gathered(lm_head), unsloth_zero3_gathered(lm_head_bias))
            lm_head, lm_head_bias = _zero3_head

        # UNSLOTH_VLLM_FP32_LM_HEAD: eager scorers share one fp32 head copy per call across mini-batches.
        import inspect as _inspect
        from unsloth_zoo.rl_replacements import chunked_hidden_states_selective_log_softmax as _projector
        from unsloth_zoo.temporary_patches.common import UNSLOTH_COMPILE_DISABLE as _scorer_eager
        from unsloth_zoo.temporary_patches.utils import (
            zero3_partitioned_training as _zero3_training,
            _devices_without_native_bf16 as _no_native_bf16,
        )
        from unsloth_zoo.fused_losses import chunked_logprob as _chunked_lp
        _projector_params = _inspect.signature(_projector).parameters
        _fp32_lm_head = _projector_params["fp32_lm_head"].default is True or (
            "fp32_lm_head_cuda" in _projector_params and _projector_params["fp32_lm_head_cuda"].default is True
            and _chunked_lp.fp32_lm_head_auto_ok(lm_head)
        )
        try:
            import torch._functorch.config as _functorch_config
            # A backward compiled outside autocast saves the scorer's in-graph fp32 cast per call: pre-cast once.
            _backward_autocast_off = getattr(_functorch_config, "backward_pass_autocast", None) == "off"
        except Exception:
            _backward_autocast_off = False
        # Pre-cast only heads without a float32-out path: a copy would turn those kernels into fp32 GEMMs.
        _fp32_copy = _fp32_lm_head and not (
            _chunked_lp.fused_fp32_logits_ok(lm_head) or _chunked_lp.fp32_out_linear_ok(lm_head)
        )
        _fp32_precast = _fp32_copy and (
            os.environ.get("UNSLOTH_GRPO_LOGPROB_RECOMPUTE", "0") == "1"
            or _scorer_eager or _zero3_training()
            # Without autocast the compiled scorer keeps its fp32 head as given: share one pre-cast copy.
            or trainer._autocast_dtype is None or not getattr(trainer, "_autocast_enabled", True)
            or _backward_autocast_off
            or (lm_head.dtype == torch.bfloat16 and (lm_head.device.type, lm_head.device.index) in _no_native_bf16())
        )
        _fp32_cache = {}

        def _fp32_bind(entropy = False):
            nonlocal lm_head, lm_head_bias
            if not _fp32_copy or lm_head.dtype == torch.float32 or not (_fp32_precast or entropy):
                return
            # FSDP2 unshard / ZeRO-3 gather swap the objects; a grad-mode change needs a fresh cast too.
            key = (lm_head, lm_head_bias, torch.is_grad_enabled())
            if _fp32_cache.get("key") is None or any(a is not b for a, b in zip(_fp32_cache["key"], key)):
                bias = None if lm_head_bias is None else lm_head_bias.to(torch.float32)
                _fp32_cache.update(key = key, value = (lm_head.to(torch.float32), bias))
            lm_head, lm_head_bias = _fp32_cache["value"]

        def _refresh_lm_head():
            # FSDP2's forward unshard swaps the Parameters: earlier bindings are metadata-only until then.
            nonlocal lm_head, lm_head_bias
            if _zero3_head is not None:
                lm_head, lm_head_bias = _zero3_head
                return
            from unsloth_zoo.fused_losses.cross_entropy_loss import unsloth_fsdp_unshard
            unsloth_fsdp_unshard(output_embeddings)
            lm_head = _head_weight()
            lm_head_bias = getattr(output_embeddings, "bias", None)

        from unsloth_zoo.rl_replacements import grpo_sampling_mask_support, grpo_truncated_support_kwargs
        _sampling_support = grpo_sampling_mask_support(trainer, kwargs.pop("sampling_mask", None))
        _support_kwargs = grpo_truncated_support_kwargs(trainer) if _sampling_support is None else {}
        # old / ref logps must be scored over the same kept set: mixing normalisations would bias every ratio.
        if _support_kwargs and (old_logps is not None or ref_logps is not None) \
                and not getattr(trainer, "_unsloth_truncated_support_scored", False):
            if not getattr(trainer, "_unsloth_truncated_support_refused", False):
                from unsloth_zoo.log import logger as _zoo_logger
                _zoo_logger.warning(
                    "Unsloth: kept-set scoring (UNSLOTH_GRPO_TRUNCATED_SUPPORT=1, or automatic for truncated "
                    "vLLM rollouts feeding the IS correction) needs an unsloth build that scores the "
                    "old / reference logprobs over the same kept set. Ignoring it: pip install -U unsloth"
                )
                trainer._unsloth_truncated_support_refused = True
            _support_kwargs = {}
        if _support_kwargs and getattr(trainer, "_unsloth_truncated_support_refused", False):
            # Unsloth found the scored policy is not the sampler, so its own kept set would not be vLLM's either.
            _support_kwargs = {}
        if _support_kwargs:
            from functools import partial
            from unsloth_zoo.rl_replacements import _GRPO_TRUNCATED_SUPPORT_STATS as _support_stats
            _support_stats["on"] += 1
            if os.environ.get("UNSLOTH_GRPO_LOGPROB_RECOMPUTE", "0") == "1":
                # The recompute helper is full-vocabulary only; the kept set needs the GRPO dispatcher.
                from unsloth_zoo.rl_replacements import (
                    grpo_chunked_hidden_states_logprobs as chunked_hidden_states_selective_log_softmax,
                )
                if not getattr(trainer, "_unsloth_truncated_support_recompute_warned", False):
                    from unsloth_zoo.log import logger as _zoo_logger
                    _zoo_logger.warning(
                        "Unsloth: UNSLOTH_GRPO_LOGPROB_RECOMPUTE=1 is not used with UNSLOTH_GRPO_TRUNCATED_SUPPORT=1; "
                        "the logprobs are scored with the standard helper over the kept set."
                    )
                    trainer._unsloth_truncated_support_recompute_warned = True
            chunked_hidden_states_selective_log_softmax = partial(
                chunked_hidden_states_selective_log_softmax, **_support_kwargs,
            )
            chunked_selective_log_softmax = partial(chunked_selective_log_softmax, **_support_kwargs)
        if _sampling_support is not None:
            _support_kwargs = {"support_sampling_mask": _sampling_support}
            chunked_hidden_states_selective_log_softmax = _sampling_support.hidden_logps
            chunked_selective_log_softmax = _sampling_support.raw_logps
        # Unsloth keeps _autocast_dtype set when it turns autocast off (float32 training without bfloat16).
        _autocast_on = trainer._autocast_dtype is not None and getattr(trainer, "_autocast_enabled", True)
        dtype_bytes = 16 if _autocast_on and trainer._autocast_dtype in [torch.float16, torch.bfloat16] else 32
        if _support_kwargs:
            # Kept-set scoring saves one more float32 [rows, vocab] tensor per chunk for the backward.
            dtype_bytes = dtype_bytes * 2

        total_rows = input_ids.shape[0]
        seq_len = input_ids.shape[1]
        hidden_dim = lm_head.shape[1]
        vocab_dim = lm_head.shape[0]
        # Imported here: this body is copied into the generated trainer.
        from unsloth_zoo.rl_replacements import grpo_forwards_are_collective, grpo_agree_mini_batch
        # Covers FSDP2 sharding and DeepSpeed ZeRO-3; Core's old / ref scoring uses the same predicate.
        _collective_forwards = grpo_forwards_are_collective(trainer.model)

        if trainer.args.unsloth_grpo_mini_batch is None:
            # Sized per call: caching in args would freeze the first step's plan.
            B, multiplier = autotune_batch_and_chunks(
                total_rows, seq_len, hidden_dim, vocab_dim, dtype_bytes, trainer.args.unsloth_logit_chunk_multiplier
            )
            # Rows per forward -> split count; floor division would put more rows in one forward than fit.
            B = max(1, -(-total_rows // B))
            if _collective_forwards:
                B = grpo_agree_mini_batch(B, input_ids.device)
        else:
            if trainer.args.unsloth_grpo_mini_batch > total_rows:
                B = total_rows
            else:
                B = trainer.args.unsloth_grpo_mini_batch

            if trainer.args.unsloth_logit_chunk_multiplier is None:
                multiplier = max(4, seq_len // 4096)
            else:
                multiplier = trainer.args.unsloth_logit_chunk_multiplier

        # Score centering: the vLLM top-k head of every completion token, in TRL's [prompt | completion] layout.
        _sc_ids = _sc_logps = None
        _sc_head_list = []
        _sc_k = 0
        if kwargs.get("loss_type", "grpo") == "reinforce" and getattr(trainer, "use_vllm", False):
            from unsloth_zoo.rl_replacements import grpo_score_centering_k as _sc_enabled_k
            _sc_k = _sc_enabled_k(trainer, kwargs, _rollout_logps_as_old, bool(_support_kwargs))
            if _sc_k:
                from unsloth_zoo.score_centering import lookup_rollout_topk as _sc_lookup
                _sc_ids, _sc_logps, _sc_matched = _sc_lookup(
                    input_ids, logits_to_keep, _sc_k, trainer.processing_class.pad_token_id,
                )
        if not _sc_k and os.environ.get("UNSLOTH_GRPO_SCORE_CENTERING", "0").strip().lower() not in ("", "0", "false", "off", "no"):
            if not (kwargs.get("loss_type", "grpo") == "reinforce" and getattr(trainer, "use_vllm", False)) \
                    and not getattr(trainer, "_unsloth_score_centering_off_warned", False):
                # grpo_score_centering_k already warns for its own refusals; only uncalled runs warn here.
                from unsloth_zoo.log import logger as _zoo_logger
                _zoo_logger.warning(
                    "Unsloth: UNSLOTH_GRPO_SCORE_CENTERING is set, but score centering needs loss_type = "
                    f"\"reinforce\" with vLLM rollouts (use_vllm = True); this run has loss_type = "
                    f"{kwargs.get('loss_type', 'grpo')!r}, use_vllm = {getattr(trainer, 'use_vllm', False)}. "
                    "Score centering is off for this run."
                )
                trainer._unsloth_score_centering_off_warned = True
            # Score centering is off for this loss: stop the generate wrapper recording heads nobody reads.
            from unsloth_zoo.score_centering import pause_score_centering_record as _sc_pause
            _sc_pause()

        # The text path rebuilds completion_mask from ids, which would undo TRL's mask_truncated_completions zeroing.
        kept_completion_rows = None
        if (
            pixel_values is None
            and getattr(trainer, "mask_truncated_completions", False)
            and torch.is_tensor(completion_mask)
            and completion_mask.dim() == 2
            and completion_mask.shape[0] == input_ids.shape[0]
        ):
            kept_completion_rows = completion_mask.sum(dim = 1, keepdim = True) > 0

        prompt_real_mask = None
        if pixel_values is None:
            left_pad_tokens_per_prompt = calculate_pad_tokens_in_prompt(input_ids, logits_to_keep, trainer.processing_class.pad_token_id)

            # When pad == eos, a prompt may hold that id as a real token: take padding from TRL's attention mask.
            from unsloth_zoo.rl_replacements import grpo_prompt_real_mask, grpo_trainer_eos_token_ids
            _pad_id = trainer.processing_class.pad_token_id
            _eos_ids = grpo_trainer_eos_token_ids(trainer)
            _distinct_pad = _pad_id not in _eos_ids
            _defer_pad_check = _distinct_pad and old_logps is None and ref_logps is None
            prompt_real_mask = grpo_prompt_real_mask(
                input_ids, attention_mask, logits_to_keep, _pad_id,
                eos_token_ids = _eos_ids, host_read = not _distinct_pad,
            )
            # Old / ref logps must use the same prompt layout, or the columns do not line up.
            _logps_prompt_from_mask = getattr(trainer, "_unsloth_grpo_logps_prompt_from_mask", False)
            if prompt_real_mask is not None and not (
                (old_logps is None or _logps_prompt_from_mask or getattr(old_logps, "_unsloth_grpo_prompt_from_mask", False))
                and (ref_logps is None or _logps_prompt_from_mask)
            ):
                prompt_real_mask = None
            if prompt_real_mask is not None and not _defer_pad_check:
                left_pad_tokens_per_prompt = (~prompt_real_mask[:, :-logits_to_keep]).sum(dim = 1)

            from unsloth_zoo.rl_replacements import grpo_pad_is_eos_rows
            # TRL's completion_mask (still the incoming one here) tells the EOS from pad-id padding.
            pad_eos_rows = grpo_pad_is_eos_rows(trainer, input_ids[:, -logits_to_keep:], completion_mask = completion_mask)
            # Old / ref logps must have scored the EOS slot too, or a 0 logp would be mixed in.
            _logps_cover_eos = getattr(trainer, "_unsloth_grpo_logps_cover_eos", False)
            if pad_eos_rows is not None and not (
                (old_logps is None or _logps_cover_eos or getattr(old_logps, "_unsloth_grpo_covers_eos", False))
                and (ref_logps is None or _logps_cover_eos)
            ):
                pad_eos_rows = None
            if prompt_real_mask is not None:
                # The real-token mask already keeps every EOS TRL keeps, in place.
                pad_eos_rows = None

            # Precomputed logps fix the window width.
            _eos_any = None
            if old_logps is not None:
                max_left_pad = old_logps.shape[1] - logits_to_keep
            elif ref_logps is not None:
                max_left_pad = ref_logps.shape[1] - logits_to_keep
            elif _defer_pad_check and prompt_real_mask is not None:
                kept = prompt_real_mask[:, -logits_to_keep:] & (input_ids[:, -logits_to_keep:] == _pad_id)
                max_left_pad, _has_kept_pad = torch.stack(
                    [torch.max(left_pad_tokens_per_prompt), kept.any().to(left_pad_tokens_per_prompt.dtype)]
                ).tolist()
                if not _has_kept_pad:
                    prompt_real_mask = None
            elif pad_eos_rows is not None:
                max_left_pad, _eos_any = torch.stack(
                    [torch.max(left_pad_tokens_per_prompt), pad_eos_rows.any().to(left_pad_tokens_per_prompt.dtype)]
                ).tolist()
            else:
                max_left_pad = torch.max(left_pad_tokens_per_prompt).item()
            # No row ends on an EOS that shares the pad id: the id rule is exact, and PrefixGrouper can stay on.
            if pad_eos_rows is not None and not (pad_eos_rows.any().item() if _eos_any is None else _eos_any):
                pad_eos_rows = None

            if prompt_real_mask is None:
                input_ids = left_pack_padding(input_ids, trainer.processing_class.pad_token_id)
            else:
                # left_pack_padding, keyed on the real-token mask instead of the pad id.
                _real_order = torch.argsort(prompt_real_mask, dim = 1, descending = True, stable = True)
                input_ids = torch.gather(input_ids, 1, _real_order)
                prompt_real_mask = torch.gather(prompt_real_mask, 1, _real_order)

            completion_input_ids = input_ids[:, -(logits_to_keep +max_left_pad):]
            completion_mask = create_completion_attention_mask(
                completion_input_ids, left_pad_tokens_per_prompt, max_left_pad, trainer.processing_class.pad_token_id,
                eos_rows = pad_eos_rows,
                real_mask = None if prompt_real_mask is None else prompt_real_mask[:, -completion_input_ids.shape[1]:],
            ).to(attention_mask.dtype)

            if _sampling_support is not None:
                _sampling_support.starts = max_left_pad - left_pad_tokens_per_prompt
            if sampling_per_token_logps is not None:
                sampling_per_token_logps = align_logprobs_with_mask(sampling_per_token_logps, completion_mask)
            else:
                sampling_per_token_logps = None
            # Per-token advantages arrive in the completion layout; (B, 1) stays a row broadcast.
            if torch.is_tensor(advantages) and advantages.dim() == 2 and advantages.shape[1] > 1 \
                    and advantages.shape != completion_mask.shape:
                advantages = align_logprobs_with_mask(advantages, completion_mask)
            if _sc_ids is not None:
                from unsloth_zoo.score_centering import align_topk_with_mask as _sc_align
                _sc_ids = _sc_align(_sc_ids, completion_mask, -1)
                _sc_logps = _sc_align(_sc_logps, completion_mask, float("-inf"))
            completion_mask = align_completion_tool_mask(tool_mask, completion_mask)
            attention_mask =  input_ids != trainer.processing_class.pad_token_id
            if prompt_real_mask is not None:
                # Real tokens that share the pad id stay visible.
                attention_mask = prompt_real_mask.clone()
            if pad_eos_rows is not None:
                # The kept EOS is a real token: the packed forward below must score it.
                _eos_width = completion_input_ids.shape[1]
                attention_mask[:, -_eos_width:] |= create_completion_attention_mask(
                    completion_input_ids, left_pad_tokens_per_prompt, max_left_pad,
                    trainer.processing_class.pad_token_id, eos_rows = pad_eos_rows,
                )
            attention_mask = attention_mask.to(attention_mask.dtype)
        else:
            pad_eos_rows = None
            completion_input_ids = input_ids[:, -logits_to_keep:]
            completion_mask = align_completion_tool_mask(tool_mask, completion_mask)

        if _rollout_logps_as_old:
            old_logps, sampling_per_token_logps = grpo_rollout_logps_as_old(sampling_per_token_logps, old_logps)

        # Taken before the zero-advantage row skip: the early compile below judges the whole micro-batch.
        _pg_warm_src = None
        if pixel_values is None:   # text only: vision paths have no left-pad counts here
            _pg_warm_real = attention_mask.to(torch.bool) if (pad_eos_rows is not None or prompt_real_mask is not None) \
                and torch.is_tensor(attention_mask) else None
            _pg_warm_src = (input_ids, left_pad_tokens_per_prompt, -(-total_rows // max(B, 1)) * input_ids.shape[1],
                            _pg_warm_real)
        # Skip zero-advantage rows (beta = 0, no entropy). Off for vision, rollout-logps pi_old, DeepSpeed /
        # FSDP (collective forwards), random forwards (masks shift), per-expert MoE layouts (None grads change AdamW).
        # cispo / sapo / vespo: per-token loss is A times a finite weight, so loss and grad are 0 at A = 0.
        _row_keep = None
        _full_rows = total_rows
        _zero_advantage_ok = (
            os.environ.get("UNSLOTH_GRPO_SKIP_ZERO_ADVANTAGE", "1") != "0"
            and float(getattr(trainer, "beta", 0.0) or 0.0) == 0.0
            # The sampler KL, like the reference KL, gives zero-advantage rows a gradient.
            and _sampler_kl_coef == 0.0
            and kwargs.get("loss_type", "grpo") in ("grpo", "bnpo", "dr_grpo", "dapo", "cispo", "sapo", "vespo", "luspo")
            and not _need_entropy
            and not _rollout_logps_as_old
            and not _rollout_metrics_all_rows
            # Retained bnpo counts the skipped rows' kept tokens, which needs their forward.
            and not (_rs_retained and kwargs.get("loss_type", "grpo") == "bnpo")
            and not _collective_forwards
            and not getattr(trainer, "is_deepspeed_enabled", False)
            and not getattr(trainer, "is_fsdp_enabled", False)
        )
        _row_policy_ok = False
        from unsloth_zoo.rl_replacements import grpo_no_signal as _grpo_no_signal
        if _zero_advantage_ok and (
            (pixel_values is None and token_type_ids is None and mm_token_type_ids is None)
            # Pictures: without other log-probs to compare with, no metric needs the scores.
            or (pixel_values is not None and old_logps is None and ref_logps is None and sampling_per_token_logps is None
                and not _store_old and _sc_ids is None and _grpo_no_signal(trainer, advantages))
        ):
            _row_policy_ok = getattr(trainer, "_unsloth_zero_advantage_policy_ok", None)
            if _row_policy_ok is None:
                from unsloth_zoo.rl_replacements import grpo_policy_is_stochastic, grpo_policy_rows_change_experts
                _row_policy_ok = not (
                    grpo_policy_is_stochastic(trainer.model) or grpo_policy_rows_change_experts(trainer.model, trainer)
                )
                trainer._unsloth_zero_advantage_policy_ok = _row_policy_ok
        if _row_policy_ok and pixel_values is not None:
            from unsloth_zoo.rl_replacements import grpo_pictures_reach_every_weight as _reach_every_weight
            _no_signal = _reach_every_weight(trainer.model, getattr(trainer, "optimizer", None))
            _row_policy_ok = False
        if _row_policy_ok:
            from unsloth_zoo.rl_replacements import grpo_zero_advantage_keep as _grpo_zero_advantage_keep
            # PrefixGrouper groups rows by prompt: pass the groups so a dropped row never makes its forward larger.
            from unsloth_zoo.rl_replacements import grpo_prefix_grouper_model_ok as _grpo_pg_model_ok
            _row_groups = None
            _row_any_zero = True
            if (
                not getattr(trainer, "use_vllm", False)
                and os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER", "1").lower() not in ("0", "false", "no", "off")
                and torch.is_tensor(advantages) and advantages.shape[0] == total_rows
                and _grpo_pg_model_ok(
                    trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper = False)
                    if hasattr(getattr(trainer, "accelerator", None), "unwrap_model") else trainer.model,
                    getattr(trainer, "num_generations", None),
                )
            ):
                _row_any_zero = bool((advantages.detach().reshape(total_rows, -1) == 0).all(dim = 1).any())
                if _row_any_zero:
                    from unsloth_zoo.rl_replacements import grpo_prompt_groups as _grpo_prompt_groups
                    _row_groups = _grpo_prompt_groups(
                        input_ids, attention_mask.to(torch.bool), logits_to_keep, left_pad_tokens_per_prompt,
                    )
            _row_keep = None if not _row_any_zero else _grpo_zero_advantage_keep(
                advantages, total_rows, prompt_groups = _row_groups,
            )
            if (_row_keep is not None or _row_groups is not None or total_rows <= 2) and _grpo_no_signal(trainer, advantages):
                # The rows are still scored, for the metrics.
                _no_signal = True
                torch.set_grad_enabled(False)
            _row_metrics = getattr(trainer, "_metrics", None)
            if isinstance(_row_metrics, dict):
                if "train" in _row_metrics:
                    _row_metrics = _row_metrics["train" if _training else "eval"]
                _row_metrics.setdefault("unsloth/zero_advantage_rows_skipped", []).append(
                    0.0 if _row_keep is None else 1.0 - _row_keep.numel() / max(total_rows, 1)
                )
        if _row_policy_ok:
            # Full-batch counts are passed even if nothing is dropped: a step without them compiles a second loss graph.
            _full_mask = completion_mask
            if kept_completion_rows is not None:
                _full_mask = _full_mask * kept_completion_rows.to(device = _full_mask.device, dtype = _full_mask.dtype)
            kwargs["full_batch_rows"] = torch.tensor(float(total_rows), dtype = torch.float32, device = completion_mask.device)
            kwargs["full_batch_tokens"] = _full_mask.to(torch.float32).sum()
        if _row_keep is not None:
            _row_keep = _row_keep.to(input_ids.device)
            _full = dict(
                mask = _full_mask, old = old_logps, sampling = sampling_per_token_logps,
                ids = completion_input_ids, advantages = advantages,
            )

            def _rows(x):
                if torch.is_tensor(x) and x.dim() > 0 and x.shape[0] == _full_rows:
                    return x.index_select(0, _row_keep.to(x.device))
                return x
            input_ids = _rows(input_ids)
            attention_mask = _rows(attention_mask)
            completion_input_ids = _rows(completion_input_ids)
            completion_mask = _rows(completion_mask)
            advantages = _rows(advantages)
            old_logps = _rows(old_logps)
            ref_logps = _rows(ref_logps)
            sampling_per_token_logps = _rows(sampling_per_token_logps)
            kept_completion_rows = _rows(kept_completion_rows)
            if _sampling_support is not None:
                _sampling_support.select(_row_keep)
            if pixel_values is None:
                left_pad_tokens_per_prompt = _rows(left_pad_tokens_per_prompt)
                pad_eos_rows = _rows(pad_eos_rows)
                prompt_real_mask = _rows(prompt_real_mask)
            if kwargs.get("sample_weight", None) is not None:
                kwargs["sample_weight"] = _rows(kwargs["sample_weight"])
            total_rows = input_ids.shape[0]
            # B is a split count: keep the rows per forward. Sized anew, few rows run one by one, which compiles again.
            B = max(1, -(-total_rows // -(-_full_rows // B)))
            trainer._unsloth_zero_advantage_rows_skipped = (
                getattr(trainer, "_unsloth_zero_advantage_rows_skipped", 0) + _full_rows - total_rows
            )

        unwrapped_model = trainer.accelerator.unwrap_model(trainer.model, keep_fp32_wrapper = False)
        # Core's GRPO wrapper averages .grad itself after backward when the loss bypasses DDP.forward.
        if _training and not _collective_forwards and getattr(lm_head, "requires_grad", False):
            _ddp = getattr(trainer, "model_wrapped", None)
            if (type(_ddp) is torch.nn.parallel.DistributedDataParallel and _ddp.module is unwrapped_model
                    and getattr(_ddp, "_unsloth_ddp_forward_with_grad", None) is False
                    and getattr(trainer.training_step, "_unsloth_grpo_ddp_sync_wrapped", False)):
                from unsloth_zoo.fused_losses.fused_linear import _GRPO_MANUAL_DDP
                _manual_ddp_token = _GRPO_MANUAL_DDP.set((lm_head, _ddp))
        if pixel_values is not None:
            # Encode each prompt's image once, not num_generations times (idempotent).
            try:
                from unsloth_zoo.vision_dedup import install_image_dedup as _install_image_dedup
                _install_image_dedup(unwrapped_model)
            except Exception:
                pass

        for module in unwrapped_model.modules():
            if hasattr(module, "_hf_hook") and hasattr(module._hf_hook, "io_same_decice"):
                module._hf_hook.io_same_decice = False
        pass

        all_logprobs_list = []
        all_entropies_list = []

        # Fused route: lm_head inputs are deferred so fused_linear_grpo_loss takes loss and gradient in one pass.
        from unsloth_zoo.rl_replacements import grpo_fused_route_ok as _grpo_fused_route_ok
        _fused_route = _grpo_fused_route_ok(
            kwargs, entropy_mask_on = _entropy_mask_on, rollout_logps_as_old = _rollout_logps_as_old,
            support_kwargs = _support_kwargs, pixel_values = pixel_values, zero3_head = _zero3_head, lm_head = lm_head,
            entropy_bonus_on = _entropy_bonus_on,
            # Below scale 2^7 the fused op's float16 gradients are less accurate than the log-prob op's.
            fp16_unscaled = (
                trainer._autocast_dtype == torch.float16 if _autocast_on else lm_head.dtype == torch.float16
            ) and (trainer.accelerator.scaler is None or trainer.accelerator.scaler.get_scale() < 128.0),
        )
        # The fused op needs pi_old before scoring and weights by scored-row counts.
        _fused_route = _fused_route and not _old_from_new and _row_keep is None and _sc_ids is None
        _fused_W = logits_to_keep + max_left_pad if pixel_values is None else logits_to_keep
        _fused_pad = []
        _fused_pack = _fused_pg = None

        def _fused_slots(rows, cols, L):
            # [rows, L] columns -> [rows, W] grid of the last W columns; anything left of it -> the spare slot
            col = cols - (L - _fused_W)
            return torch.where(col >= 0, rows * _fused_W + col, torch.full_like(col, total_rows * _fused_W))

        # No width dispatch here: unsloth rewrites every `if <x>.shape[-1] == lm_head.shape[1]:` in this function.
        def _hidden_logps_and_entropies(hidden_states, ids, chunks):
            logps, entropies = _entropy_log_softmax(
                hidden_states, lm_head, ids, chunks,
                logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                lm_head_bias = lm_head_bias, return_entropy = True,
                # Entropy reaches the loss only through the entropy bonus; a mask / metric needs no gradient.
                entropy_requires_grad = _entropy_bonus_on,
            )
            if _support_kwargs:
                # Entropies stay full-vocabulary as TRL's; the logprobs take the kept set
                logps = chunked_hidden_states_selective_log_softmax(
                    hidden_states, lm_head, ids, chunks,
                    logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                    lm_head_bias = lm_head_bias,
                )
            return logps, entropies

        def _raw_logits_entropies(logits):
            # The forward already scaled / softcapped these logits.
            if _entropy_bonus_on:
                # Recomputed in backward: autograd would keep two fp32 [rows, V] tensors for the bonus gradient.
                from unsloth_zoo.rl_replacements import grpo_raw_logits_entropy
                return grpo_raw_logits_entropy(logits, temperature)
            # Mask only (top_entropy_quantile): TRL scores entropies under no_grad.
            from unsloth_zoo.rl_replacements import grpo_raw_entropy_rows
            with torch.no_grad():
                out = grpo_raw_entropy_rows(logits.reshape(-1, logits.shape[-1]), temperature)[0]
                return out.reshape(logits.shape[:-1])

        import math
        total_samples = input_ids.shape[0]
        batch_size = math.ceil(total_samples / B)
        input_ids_chunks = []
        attention_mask_chunks = []
        completion_ids_chunks = []
        for start in range(0, total_samples, batch_size):
            end = min(start + batch_size, total_samples)
            input_ids_chunks.append(input_ids[start:end])
            attention_mask_chunks.append(attention_mask[start:end])
            completion_ids_chunks.append(completion_input_ids[start:end])

        # Shared with the no-grad pass, so the two cannot slice the same tensors differently.
        vision_chunks = _grpo_vision_chunks(vision_inputs, total_samples, batch_size)

        zipped_inputs = zip(
            input_ids_chunks,
            attention_mask_chunks,
            vision_chunks,
            completion_ids_chunks,
        )

        # Imported in the body: the generated trainer copies this source without the module imports.
        from contextlib import nullcontext

        if not _autocast_on:
            autocaster = nullcontext()
        else:
            autocaster = torch.amp.autocast(device_type = trainer.model.device.type, dtype = trainer._autocast_dtype)

        from unsloth_zoo.temporary_patches.common import UNSLOTH_ENABLE_LOGGING

        # The env gate is checked first so =0 never imports PrefixGrouper code; () means off.
        _pg_funcs = getattr(grpo_accumulated_loss, "_pg_funcs", None)
        if _pg_funcs is None:
            _pg_funcs = ()
            if os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER", "1").lower() not in (
                "0", "false", "no", "off",
            ):
                try:
                    from unsloth.utils.prefix_grouper import (
                        build_group_layout as _pg_build_layout,
                        prefix_grouper_enabled as _pg_enabled_fn,
                        verify_on as _pg_verify_on,
                        tol_ok as _pg_tol_ok,
                        TOL_KILL as _PG_TOL_KILL,
                    )
                    _pg_funcs = (
                        _pg_build_layout, _pg_enabled_fn, _pg_verify_on, _pg_tol_ok, _PG_TOL_KILL,
                    )
                except Exception:
                    _pg_funcs = ()
            grpo_accumulated_loss._pg_funcs = _pg_funcs
        # Off under vLLM: rollout dominates the step, so the first-use self-verify is net overhead.
        _pg_engage = bool(_pg_funcs) and not getattr(trainer, "use_vllm", False)
        # PrefixGrouper's forward counts are rank-local. Its own line: unsloth rewrites the one above.
        _pg_engage = _pg_engage and not _collective_forwards
        # An older builder finds real tokens by pad id, so it would drop kept pad-id tokens.
        _pg_real_mask = None
        if pad_eos_rows is not None or prompt_real_mask is not None:
            if _pg_engage and getattr(_pg_funcs[0], "_unsloth_real_mask", False) and torch.is_tensor(attention_mask):
                _pg_real_mask = attention_mask.to(torch.bool)
            else:
                _pg_engage = False
        # Score centering gathers its heads in the packed or padded forward; PrefixGrouper's would skip them.
        _pg_engage = _pg_engage and _sc_ids is None and "support_sampling_mask" not in (_support_kwargs or {})

        # PrefixGrouper forwards each shared prompt once plus its G suffixes; if off or unverified, rows run packed.
        _pg_result = None
        _pg_entropies = None
        _pg_use = False
        _pg_skip_pack = False
        _pg_num_gen = getattr(trainer, "num_generations", None)
        if _pg_engage and _pg_funcs:
            try:
                _pg_build_layout, _pg_enabled_fn, _pg_verify_on, _pg_tol_ok, _PG_TOL_KILL = _pg_funcs
                # Older unsloth takes no argument.
                try:
                    _pg_model_ok = _pg_enabled_fn(unwrapped_model)
                except TypeError:
                    _pg_model_ok = _pg_enabled_fn()
                from unsloth_zoo.rl_replacements import grpo_prefix_grouper_model_ok as _grpo_pg_static_ok
                _pg_engage = (
                    _pg_model_ok
                    and pixel_values is None
                    and token_type_ids is None
                    and mm_token_type_ids is None
                    and _grpo_pg_static_ok(unwrapped_model, _pg_num_gen)
                )
            except Exception:
                _pg_engage = False
        else:
            _pg_engage = False
        _pg_layout = None
        _pg_trusted = False
        if _pg_engage:
            try:
                _pg_pad_id = trainer.processing_class.pad_token_id
                # Original left-pad counts keep the prefix/suffix split equal to the packed path's _pack_cstart.
                _pg_sw = getattr(getattr(unwrapped_model, "config", None), "sliding_window", None)
                if not (isinstance(_pg_sw, int) and _pg_sw > 0):
                    _pg_sw = None
                _pg_layout = _pg_build_layout(
                    input_ids, logits_to_keep, _pg_pad_id, _pg_num_gen, left_pad_tokens_per_prompt,
                    max_segment_cap = _pg_sw,
                    **({} if _pg_real_mask is None else {"real_mask": _pg_real_mask}),
                )
                _pg_unsafe = getattr(unwrapped_model, "_unsloth_prefix_grouper_grad_unsafe", None)
                if _pg_unsafe is None:
                    _pg_unsafe = set()
                if _pg_layout is not None and _pg_layout.signature in _pg_unsafe:
                    _pg_layout = None
                elif _pg_layout is not None and _pg_layout.flat_ids.shape[1] > batch_size * input_ids.shape[1]:
                    # Over one padded mini-batch's tokens: the chunked loop keeps the mini-batch cap.
                    _pg_layout = None
                elif _pg_layout is not None:
                    _pg_layout.W = logits_to_keep + max_left_pad
                    _pg_verified = getattr(unwrapped_model, "_unsloth_prefix_grouper_grad_verified", None)
                    # Trust only lengths within the verified envelope: re-verify when T or the longest segment grows.
                    _pg_T = int(_pg_layout.flat_ids.shape[1])
                    _pg_maxseg = int(_pg_layout.position_ids.max()) + 1
                    _pg_env = (
                        _pg_verified.get(_pg_layout.signature)
                        if isinstance(_pg_verified, dict) else None
                    )
                    if (not _pg_verify_on()) or (
                        _pg_env is not None and _pg_T <= _pg_env[0] and _pg_maxseg <= _pg_env[1]
                    ):
                        _pg_trusted = True
                        _pg_skip_pack = True
            except Exception as _pg_err:
                from unsloth_zoo.out_of_memory import is_out_of_memory
                _pg_layout = None
                _pg_trusted = False
                _pg_skip_pack = False
                if is_out_of_memory(_pg_err):
                    torch.cuda.empty_cache()
                os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1"
                if UNSLOTH_ENABLE_LOGGING:
                    print(f"[Unsloth] GRPO PrefixGrouper (grad) disabled (fell back to packed): {_pg_err!r}", flush = True)
        # Compile PrefixGrouper's kernels early even below min_saved: a later batch can engage it and stall mid-run.
        if (
            _pg_engage
            and _pg_layout is None
            and _pg_warm_src is not None
            and input_ids.is_cuda
            and not getattr(unwrapped_model, "_unsloth_prefix_grouper_warmed", False)
            and os.environ.get("UNSLOTH_GRPO_PREFIX_GROUPER_WARMUP", "1").lower() not in ("0", "false", "no", "off")
        ):
            _pg_warm = None
            try:
                _pg_warm_ids, _pg_warm_lp, _pg_warm_cap, _pg_warm_real = _pg_warm_src
                _pg_warm = _pg_build_layout(
                    _pg_warm_ids, logits_to_keep, _pg_pad_id, _pg_num_gen, _pg_warm_lp,
                    apply_tokr_gate = False, max_segment_cap = _pg_sw,
                    **({} if _pg_warm_real is None else {"real_mask": _pg_warm_real}),
                )
                _pg_warm_T = None if _pg_warm is None else int(_pg_warm.flat_ids.shape[1])
                if _pg_warm_T is not None and _pg_warm_T <= _pg_warm_cap:
                    _pg_warm_dev = [_pg_warm_ids.device] if _pg_warm_ids.device.type == "cuda" else []
                    # The packing probe's eager_on_recompile may still be on, and nothing would compile.
                    from unsloth_zoo.temporary_patches.utils import unsloth_training_stance
                    unsloth_training_stance()
                    with torch.no_grad(), torch.random.fork_rng(devices = _pg_warm_dev), autocaster:
                        unwrapped_model(
                            input_ids = _pg_warm.flat_ids,
                            position_ids = _pg_warm.position_ids,
                            prefix_seg_info = _pg_warm.prefix_seg_info,
                            use_cache = False,
                        )
                    unwrapped_model._unsloth_prefix_grouper_warmed = True
                    if UNSLOTH_ENABLE_LOGGING:
                        print(f"[Unsloth] GRPO PrefixGrouper (grad) first-use kernels compiled early (T={_pg_warm_T})", flush = True)
            except Exception as _pg_err:
                from unsloth_zoo.out_of_memory import is_out_of_memory
                unwrapped_model._unsloth_prefix_grouper_warmed = True
                # A compile failure already turned PG off in its kernel module.
                if is_out_of_memory(_pg_err):
                    torch.cuda.empty_cache()
                if UNSLOTH_ENABLE_LOGGING:
                    print(f"[Unsloth] GRPO PrefixGrouper (grad) early compile skipped: {_pg_err!r}", flush = True)
            _pg_warm = None
        _pg_warm_src = None

        # A packed or PrefixGrouper forward that is dropped below must not hold the gradients until the step.
        from unsloth_zoo.weight_uses import WeightUses
        _uses_before = WeightUses(unwrapped_model)
        # ---- Sequence packing (default-on; disable with UNSLOTH_GRPO_SEQ_PACKING=0) ----
        # One block-diagonal [1, sum L] forward replaces the padded loop, verified against per-row forwards.
        _sc_pack_head = None
        if _sc_ids is not None and pixel_values is None and _sc_ids.shape[1] != logits_to_keep + max_left_pad:
            _pg_skip_pack = True  # heads not in the [rows, W] loss window: the padded loop gathers them
        new_logprobs = None
        _pack_result = None
        _pack_use = False
        _pack_T = None
        # True only while the packed forward and scatter run: an OOM elsewhere is not a length limit.
        _pack_in_packed = False
        _pack_enabled = os.environ.get("UNSLOTH_GRPO_SEQ_PACKING", "1").lower() not in ("0", "false", "no", "off")
        _pack_ok = getattr(unwrapped_model, "_unsloth_seq_packing_grad_ok", None)
        # Collective forwards: the packed forward and its per-row verify are rank-local, like PG above.
        if (_pack_enabled and not _pg_skip_pack and not _collective_forwards and pixel_values is None
                and token_type_ids is None and mm_token_type_ids is None and _pack_ok is not False):
            try:
                # Imported here: this body is copied into the generated trainer.
                from unsloth_zoo.rl_replacements import (
                    grpo_nonzero_static, grpo_host_lengths_to_device, grpo_packing_verify_rows, grpo_packing_trusted_bound,
                    grpo_packing_reference_forward, grpo_first_packed_batch_diff,
                )
                _pack_pad_id = trainer.processing_class.pad_token_id
                _pack_keep = input_ids != _pack_pad_id
                if pad_eos_rows is not None or prompt_real_mask is not None:
                    # Keep the real EOS / prompt tokens that share the pad id, as attention_mask does.
                    _pack_keep = attention_mask.to(torch.bool)
                _pack_lengths = _pack_keep.sum(dim = 1)
                _pack_L = input_ids.shape[1]
                _pack_csum = _pack_keep.cumsum(dim = 1)
                # Per-row completion start after left-packing; must match create_completion_attention_mask.
                _pack_cstart = (_pack_L - logits_to_keep) - left_pad_tokens_per_prompt  # [rows]
                # Loss targets; their count sizes the index below without a mask sync.
                _pack_ctgt_2d = (_pack_keep & (_pack_csum > 1)) & (
                    torch.arange(_pack_L, device = input_ids.device) >= _pack_cstart.to(input_ids.device).unsqueeze(1)
                )
                # The one host read per packed batch: keep every count in this single transfer.
                _pack_rows = _pack_lengths.shape[0]
                _pack_ccount = completion_mask.sum(dim = 1).to(device = _pack_lengths.device, dtype = torch.long)
                _pack_meta_cpu = torch.cat([
                    _pack_lengths.to(torch.long),
                    _pack_ccount,
                    _pack_ctgt_2d.sum(dim = 1).to(torch.long),
                    (_pack_ccount > 0).sum().reshape(1),
                    _pack_ctgt_2d.sum().to(torch.long).reshape(1),
                ]).tolist()
                _pack_lengths_cpu = _pack_meta_cpu[:_pack_rows]
                _pack_ccount_cpu = _pack_meta_cpu[_pack_rows : 2 * _pack_rows]
                _pack_ntgt_cpu = _pack_meta_cpu[2 * _pack_rows : 3 * _pack_rows]
                _pack_active_cpu, _pack_ntgt = _pack_meta_cpu[-2], _pack_meta_cpu[-1]
                _pack_nz_cpu = [_n for _n in _pack_lengths_cpu if _n > 0]
                _pack_T = sum(_pack_nz_cpu)
                _pack_W = logits_to_keep + max_left_pad
                _pack_maxseg = max(_pack_nz_cpu) if _pack_nz_cpu else 0
                # Rows past the sliding window pack only if split per document or the attention is known to keep the window.
                _pack_sw = getattr(getattr(unwrapped_model, "config", None), "sliding_window", None)
                _pack_sw_ok = (
                    getattr(unwrapped_model, "_unsloth_packed_rows_per_document", False) is True
                    or getattr(unwrapped_model, "_unsloth_packed_rows_keep_window", False)
                    == getattr(getattr(unwrapped_model, "config", None), "_attn_implementation", None)
                    or not (isinstance(_pack_sw, int) and _pack_sw > 0 and _pack_maxseg > _pack_sw)
                )
                _pack_unsafe = getattr(unwrapped_model, "_unsloth_seq_packing_grad_unsafe_T", None)
                # Each bin of whole rows stays within one padded mini-batch's tokens; None: one row alone does not fit.
                from unsloth_zoo.rl_replacements import (
                    grpo_packing_bins, grpo_packing_forward_tokens, grpo_packing_multirow_counts,
                )
                # The model re-pads each packed forward to one row per document: bins and sizes count that.
                _pack_per_doc = getattr(unwrapped_model, "_unsloth_packed_rows_per_document", False) is True
                _pack_bins = grpo_packing_bins(_pack_lengths_cpu, batch_size * _pack_L, padded = _pack_per_doc)
                _pack_capped = _pack_bins is None
                if _pack_bins is not None and (_pack_per_doc or len(_pack_bins) > 1):
                    # _pack_T becomes the largest packed forward's tokens, which the trust, unsafe and OOM limits refer to.
                    _pack_T = grpo_packing_forward_tokens(_pack_lengths_cpu, _pack_bins, padded = _pack_per_doc)
                # Skip known-unsafe lengths before the flatten, so a capped batch costs one sync.
                _pack_capped = _pack_capped or (_pack_unsafe is not None and _pack_T >= _pack_unsafe)
                if not _pack_capped:
                    _pack_active = _pack_active_cpu
                    if len(_pack_bins) > 1:
                        # Only a bin with >= 2 scored rows tests cross-row isolation: count the fullest bin's.
                        _pack_active = max(
                            sum(1 for _c in _pack_ccount_cpu[_b_lo:_b_hi] if _c > 0) for _b_lo, _b_hi in _pack_bins
                        )

                def _pack_row_logps(hidden_states, ids):
                    _refresh_lm_head()
                    if hidden_states.shape[-1] == lm_head.shape[1]:
                        _fp32_bind()
                        return chunked_hidden_states_selective_log_softmax(
                            hidden_states, lm_head, ids, 1,
                            logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                            lm_head_bias = lm_head_bias,
                        )[0]
                    return chunked_selective_log_softmax(
                        hidden_states, ids, temperature = temperature, chunks = 1,
                    )[0]

                def _pack_first_batch_ok():
                    # Compare the first packed batch uncompiled: a refused one would have compiled its blocks for nothing.
                    if _sampling_support is not None:
                        return True
                    lo, hi = max(_pack_bins, key = lambda b: sum(1 for c in _pack_ccount_cpu[b[0]:b[1]] if c > 0))
                    with torch.no_grad(), autocaster:
                        diff = grpo_first_packed_batch_diff(
                            unwrapped_model, lambda: [input_ids[i][_pack_keep[i]] for i in range(lo, hi)],
                            _pack_ntgt_cpu[lo:hi], _pack_row_logps,
                        )
                    if diff is None or diff < 7e-1:
                        return True
                    if diff >= 1.5:
                        unwrapped_model._unsloth_seq_packing_grad_ok = False
                    else:
                        unwrapped_model._unsloth_seq_packing_grad_unsafe_T = _pack_T
                    if UNSLOTH_ENABLE_LOGGING:
                        print(f"[Unsloth] GRPO seq-packing (grad) refused before compiling at T={_pack_T} (diff={diff:.3f})", flush = True)
                    return False

                # A single row stays padded: a one-document stream would recompile every compiled decoder layer.
                if (not _pack_capped) and _pack_T >= 2 and len(_pack_nz_cpu) >= 2 and _pack_sw_ok \
                        and (_pack_ok is True or (_pack_active >= 2 and _pack_first_batch_ok())):
                    _pack_defer = (
                        _fused_route and _pg_layout is None and _pack_ok is True
                        and os.environ.get("UNSLOTH_GRPO_SEQ_PACKING_VERIFY", "0") != "1"
                        and _pack_T <= int(getattr(unwrapped_model, "_unsloth_seq_packing_grad_verified_T", 0))
                        and _pack_maxseg <= int(getattr(unwrapped_model, "_unsloth_seq_packing_grad_verified_seg", 0))
                    )
                    _pack_tgts, _pack_sels, _pack_ents, _fused_pack = [], [], [], ([] if _pack_defer else None)
                    _sc_pack_parts = []
                    _pack_in_packed = True
                    for _b_lo, _b_hi in _pack_bins:
                        _pack_bin_T = sum(_pack_lengths_cpu[_b_lo:_b_hi])
                        if _pack_bin_T == 0:
                            continue
                        _pack_nz_idx = grpo_nonzero_static(_pack_keep[_b_lo:_b_hi], _pack_bin_T)     # [T, 2] = (row, col)
                        if _b_lo:
                            _pack_nz_idx = _pack_nz_idx + torch.tensor(
                                [_b_lo, 0], dtype = _pack_nz_idx.dtype, device = _pack_nz_idx.device,
                            )
                        _pack_flat_ids = input_ids[_pack_nz_idx[:, 0], _pack_nz_idx[:, 1]].unsqueeze(0)
                        _pack_psl = grpo_host_lengths_to_device(
                            [_n for _n in _pack_lengths_cpu[_b_lo:_b_hi] if _n > 0], input_ids.device,
                        )
                        # 0-based position_ids per segment
                        _pack_pos = (_pack_csum - 1)[_pack_nz_idx[:, 0], _pack_nz_idx[:, 1]].unsqueeze(0)
                        _pack_chunks = max(1, (_b_hi - _b_lo) * multiplier)
                        _pack_within = _pack_nz_idx[1:, 0] == _pack_nz_idx[:-1, 0]     # [T-1]
                        _pack_ctgt = (_pack_nz_idx[1:, 1] >= _pack_cstart[_pack_nz_idx[1:, 0]]) & _pack_within
                        _pack_ctgt_idx = grpo_nonzero_static(_pack_ctgt, sum(_pack_ntgt_cpu[_b_lo:_b_hi])).squeeze(1)
                        _fused_bin = None
                        _sc_both = None
                        with autocaster:
                            # use_cache=False: a KV cache silently disables varlen packing
                            _pack_hidden = unwrapped_model(
                                input_ids = _pack_flat_ids,
                                position_ids = _pack_pos,
                                packed_seq_lengths = _pack_psl,
                                use_cache = False,
                            ).logits
                            _refresh_lm_head()
                            # `.logits` may hold hidden states or real [T, vocab] logits: dispatch on width.
                            _pack_h   = _pack_hidden[0, :-1, :][_pack_ctgt_idx].unsqueeze(0)
                            _pack_tid = _pack_flat_ids[0, 1:][_pack_ctgt_idx].unsqueeze(0)
                            if _sampling_support is not None:
                                _sampling_support.at(
                                    _pack_nz_idx[1:, 0][_pack_ctgt_idx],
                                    _pack_nz_idx[1:, 1][_pack_ctgt_idx] - (_pack_L - _pack_W),
                                )
                            if _pack_h.shape[-1] == lm_head.shape[1]:
                                _fp32_bind(_need_entropy)
                                if _pack_defer:
                                    # trusted shape, so no verify reads these values: the loss scores them
                                    _fused_bin = (_pack_h[0], _pack_tid[0])
                                    _pack_sel = _pack_h.new_zeros(_pack_tid.shape[1], dtype = torch.float32)
                                    _pack_ent = _pack_sel
                                elif _need_entropy:
                                    _pack_sel, _pack_ent = _hidden_logps_and_entropies(_pack_h, _pack_tid, _pack_chunks)
                                    _pack_sel, _pack_ent = _pack_sel[0], _pack_ent[0]
                                else:
                                    _sc_both = None
                                    if _sc_ids is not None:
                                        from unsloth_zoo.score_centering import grpo_fused_logps_and_head as _sc_fused
                                        _sc_r = _pack_nz_idx[1:, 0][_pack_ctgt_idx]
                                        _sc_c = _pack_nz_idx[1:, 1][_pack_ctgt_idx] - (_pack_L - _pack_W)
                                        _sc_ids = _sc_ids.to(_sc_r.device)
                                        _sc_both = _sc_fused(
                                            _pack_h, lm_head, _pack_tid, _sc_ids[_sc_r, _sc_c].unsqueeze(0),
                                            logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                                            lm_head_bias = lm_head_bias,
                                        )
                                    if _sc_both is not None:
                                        _pack_sel = _sc_both[0][0]
                                        _sc_pack_parts.append((_sc_r, _sc_c, _sc_both[1][0]))
                                    else:
                                        _pack_sel = chunked_hidden_states_selective_log_softmax(
                                            _pack_h, lm_head, _pack_tid, _pack_chunks,
                                            logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                                            lm_head_bias = lm_head_bias,
                                        )[0]
                            else:
                                # Raw logits: the forward already applied scale/softcap.
                                _pack_sel = chunked_selective_log_softmax(
                                    _pack_h, _pack_tid,
                                    temperature = temperature, chunks = _pack_chunks,
                                )[0]
                                if _need_entropy:
                                    _pack_ent = _raw_logits_entropies(_pack_h)[0]
                            if _sc_ids is not None and _sc_both is None:
                                # The centering head at the same packed rows, at the padded loop's rows per chunk.
                                from unsloth_zoo.score_centering import grpo_topk_head_logprobs as _sc_head_logprobs
                                _sc_r = _pack_nz_idx[1:, 0][_pack_ctgt_idx]
                                _sc_c = _pack_nz_idx[1:, 1][_pack_ctgt_idx] - (_pack_L - _pack_W)
                                _sc_ids = _sc_ids.to(_sc_r.device)
                                _sc_n = sum(_pack_ntgt_cpu[_b_lo:_b_hi])
                                _sc_pack_parts.append((_sc_r, _sc_c, _sc_head_logprobs(
                                    _pack_h, lm_head, _sc_ids[_sc_r, _sc_c].unsqueeze(0),
                                    max(1, -(-_sc_n * multiplier // max(1, _pack_W))),
                                    logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                                    lm_head_bias = lm_head_bias,
                                )[0]))
                        # GPT-OSS offload race guard
                        device_synchronize()
                        # each completion logprob's (row, col), so [:, -_pack_W:] matches padded
                        _pack_tgt = (_pack_nz_idx[1:, 0] * _pack_L + _pack_nz_idx[1:, 1])[_pack_ctgt_idx]
                        if _fused_bin is not None:
                            _fused_pack.append(_fused_bin + (_fused_slots(_pack_tgt // _pack_L, _pack_tgt % _pack_L, _pack_L),))
                        _pack_tgts.append(_pack_tgt)
                        _pack_sels.append(_pack_sel.to(torch.float32))
                        if _need_entropy:
                            _pack_ents.append(_pack_ent.to(torch.float32))
                        _pack_hidden = _pack_h = None
                    _pack_tgt = _pack_tgts[0] if len(_pack_tgts) == 1 else torch.cat(_pack_tgts)
                    _pack_result = torch.zeros(
                        total_rows * _pack_L, dtype = torch.float32, device = input_ids.device,
                    ).index_put(
                        (_pack_tgt,), _pack_sels[0] if len(_pack_sels) == 1 else torch.cat(_pack_sels),
                    ).view(total_rows, _pack_L)[:, -_pack_W:]
                    if _need_entropy:
                        _pack_entropies = torch.zeros(
                            total_rows * _pack_L, dtype = torch.float32, device = input_ids.device,
                        ).index_put(
                            (_pack_tgt,), _pack_ents[0] if len(_pack_ents) == 1 else torch.cat(_pack_ents),
                        ).view(total_rows, _pack_L)[:, -_pack_W:]
                    _pack_tgts = _pack_sels = _pack_ents = None
                    if _sc_pack_parts:
                        _sc_r = torch.cat([_x[0] for _x in _sc_pack_parts])
                        _sc_c = torch.cat([_x[1] for _x in _sc_pack_parts])
                        _sc_ph = torch.cat([_x[2] for _x in _sc_pack_parts])
                        _sc_pack_head = _sc_ph.new_zeros((total_rows, _pack_W, _sc_ph.shape[-1])).index_put(
                            (_sc_r, _sc_c), _sc_ph,
                        )
                        _sc_pack_cov = torch.zeros(
                            (total_rows, _pack_W), dtype = torch.bool, device = _sc_r.device,
                        ).index_put((_sc_r, _sc_c), torch.ones_like(_sc_r, dtype = torch.bool))
                    _sc_pack_parts = _sc_r = _sc_c = _sc_ph = None
                    _pack_in_packed = False
                    # Re-verify when T or the longest segment grows: a LongRoPE cache switch can change the result.
                    _pack_vT = int(getattr(unwrapped_model, "_unsloth_seq_packing_grad_verified_T", 0))
                    _pack_vS = int(getattr(unwrapped_model, "_unsloth_seq_packing_grad_verified_seg", 0))
                    _pack_force_verify = os.environ.get("UNSLOTH_GRPO_SEQ_PACKING_VERIFY", "0") == "1"
                    if (not _pack_force_verify) and _pack_ok is True and _pack_T <= _pack_vT and _pack_maxseg <= _pack_vS:
                        _pack_use = True
                    else:
                        # Verify against the per-row forward; a re-verify of trusted packing scores only a few rows.
                        _pack_vrows = grpo_packing_verify_rows(
                            _pack_lengths_cpu, grpo_packing_multirow_counts(_pack_ccount_cpu, _pack_bins),
                            _pack_ok is True and _pack_vT > 0,
                            model = unwrapped_model,
                        )
                        _pack_ref = torch.zeros_like(_pack_result)
                        with torch.no_grad(), autocaster:
                            for _pack_i in _pack_vrows:
                                _pack_ni = _pack_lengths_cpu[_pack_i]
                                if _pack_ni < 2: continue
                                _pack_rmask = _pack_keep[_pack_i]
                                _pack_real = input_ids[_pack_i][_pack_rmask].unsqueeze(0)
                                _pack_rpos = torch.arange(_pack_ni, device = input_ids.device).unsqueeze(0)
                                _pack_rh = grpo_packing_reference_forward(
                                    unwrapped_model, input_ids = _pack_real, position_ids = _pack_rpos, use_cache = False,
                                ).logits
                                _refresh_lm_head()
                                _pack_rcols = _pack_rmask.nonzero(as_tuple = False).squeeze(1)[1:] - (_pack_L - _pack_W)
                                if _sampling_support is not None:
                                    _sampling_support.at(_pack_i, _pack_rcols)
                                _pack_rsel = _pack_row_logps(_pack_rh[:, :-1, :], _pack_real[:, 1:])
                                _pack_rkeep = _pack_rcols >= 0
                                _pack_ref[_pack_i, _pack_rcols[_pack_rkeep]] = _pack_rsel[_pack_rkeep].to(torch.float32)
                        device_synchronize()
                        # Compare over the loss-mask region, before any tool_mask is applied.
                        _pack_cm = create_completion_attention_mask(
                            input_ids[:, -_pack_W:], left_pad_tokens_per_prompt, max_left_pad, _pack_pad_id,
                            eos_rows = pad_eos_rows,
                            real_mask = None if prompt_real_mask is None else _pack_keep[:, -_pack_W:],
                        ).float()
                        if len(_pack_vrows) < total_rows:
                            # rows not scored alone have no reference: leave them out of the compare
                            _pack_vsel = torch.zeros(total_rows, 1, dtype = _pack_cm.dtype, device = _pack_cm.device)
                            _pack_vsel[_pack_vrows] = 1
                            _pack_cm = _pack_cm * _pack_vsel
                        _pack_diff = float(((_pack_result.detach() - _pack_ref).abs() * _pack_cm).max())
                        if UNSLOTH_ENABLE_LOGGING:
                            print(f"[Unsloth] GRPO seq-packing (grad) verify: T={_pack_T} bins={len(_pack_bins)} maxseg={_pack_maxseg} rows={len(_pack_vrows)}/{total_rows} packed-vs-perrow max|d|={_pack_diff:.4f}", flush = True)
                        # floor ~0.25 through different kernels; cross-sample contamination is >= 2.4
                        if _pack_diff < 7e-1:
                            unwrapped_model._unsloth_seq_packing_grad_ok = True
                            # Widen the trusted shape only when >= 2 completion rows exercised cross-sample packing.
                            if _pack_active >= 2:
                                unwrapped_model._unsloth_seq_packing_grad_verified_T = max(
                                    _pack_vT, grpo_packing_trusted_bound(unwrapped_model, _pack_T),
                                )
                                unwrapped_model._unsloth_seq_packing_grad_verified_seg = max(
                                    _pack_vS, grpo_packing_trusted_bound(unwrapped_model, _pack_maxseg),
                                )
                            _pack_ok = True
                            _pack_use = True
                        else:
                            _pack_use = False
                            if _pack_diff >= 1.5:
                                # A large mismatch means contamination (attention ignores the packed mask): disable packing for this model.
                                unwrapped_model._unsloth_seq_packing_grad_ok = False
                            else:
                                # A moderate mismatch is likely a length boundary (LongRoPE): keep packing smaller shapes.
                                unwrapped_model._unsloth_seq_packing_grad_unsafe_T = (
                                    _pack_T if _pack_unsafe is None else min(_pack_unsafe, _pack_T)
                                )
                            if UNSLOTH_ENABLE_LOGGING:
                                print(f"[Unsloth] GRPO seq-packing (grad) fell back at T={_pack_T} (diff={_pack_diff:.3f})", flush = True)
            except Exception as _pack_err:
                from unsloth_zoo.out_of_memory import is_out_of_memory
                # Drop every finished bin's graph too, before the padded loop runs.
                _pack_hidden = _pack_h = None
                _pack_sel = _pack_ent = None
                _pack_tgts = _pack_sels = _pack_ents = None
                _sc_pack_parts = _sc_pack_head = _sc_ph = _sc_pack_cov = None
                _fused_pack = None
                _pack_result = None
                _pack_use = False
                if is_out_of_memory(_pack_err):
                    torch.cuda.empty_cache()
                if is_out_of_memory(_pack_err) and _pack_in_packed and _pack_T is not None:
                    # an OOM in the packed forward means this length does not fit, not that packing is wrong
                    _pack_unsafe = getattr(unwrapped_model, "_unsloth_seq_packing_grad_unsafe_T", None)
                    _pack_unsafe = _pack_T if _pack_unsafe is None else min(_pack_unsafe, _pack_T)
                    unwrapped_model._unsloth_seq_packing_grad_unsafe_T = _pack_unsafe
                    if UNSLOTH_ENABLE_LOGGING:
                        print(f"[Unsloth] GRPO sequence-packing OOM at T={_pack_T}: packing capped below T={_pack_unsafe}, this batch uses the padded loop: {_pack_err!r}", flush = True)
                else:
                    unwrapped_model._unsloth_seq_packing_grad_ok = False
                    if UNSLOTH_ENABLE_LOGGING:
                        print(f"[Unsloth] GRPO sequence-packing disabled (fell back to padded): {_pack_err!r}", flush = True)
        # ---- PrefixGrouper resolution + first-use self-verify (grad) ----
        # Verify runs under no_grad and a separate grad forward follows, so backward sees no inference tensors.
        def _pg_grad_forward(defer = False, entropy = False):
            _pg_chunks = max(1, total_rows * multiplier)
            _pg_raw = False
            try:
                from unsloth_zoo.temporary_patches.moe_gc_keep_base import keep_base_suspended as _pg_no_keep
            except ImportError:
                from contextlib import nullcontext as _pg_no_keep
            with autocaster:
                # Eager PG layers would keep each MoE layer's 16-bit expert outputs until backward: replay them.
                with _pg_no_keep():
                    _h = unwrapped_model(
                        input_ids = _pg_layout.flat_ids,
                        position_ids = _pg_layout.position_ids,
                        prefix_seg_info = _pg_layout.prefix_seg_info,
                        use_cache = False,
                    ).logits
                # PG's kernels are compiled now, so no early warm-up forward later.
                unwrapped_model._unsloth_prefix_grouper_warmed = True
                _refresh_lm_head()
                # Raw logits already have scale/softcap applied; the helper keeps the signature extract_logps calls.
                if _h.shape[-1] != lm_head.shape[1]:
                    _pg_raw = True
                    def _pg_fn(_pg_h, _pg_lm, _pg_ids, _pg_n, _pg_lsm, _pg_lsd, _pg_lsc, _pg_t):
                        return chunked_selective_log_softmax(
                            _pg_h, _pg_ids, temperature = _pg_t, chunks = _pg_n,
                        )
                else:
                    _fp32_bind(entropy)
                    if defer:
                        # The loss scores these rows: return (placeholder log-probs, (hidden, ids, slots)).
                        _pg_lay = _pg_layout
                        _pg_dev = _h.device
                        _pg_items = (
                            _h[0, _pg_lay.tgt_pred.to(_pg_dev), :],
                            _pg_lay.flat_ids[0, _pg_lay.tgt_flat].to(_pg_dev),
                            _fused_slots(_pg_lay.tgt_rows.to(_pg_dev), _pg_lay.tgt_cols.to(_pg_dev), _pg_lay.L),
                        )
                        device_synchronize()
                        return torch.zeros(total_rows, _fused_W, device = _pg_dev, dtype = torch.float32), _pg_items
                    _pg_fn = chunked_hidden_states_selective_log_softmax
                    if lm_head_bias is not None:
                        from functools import partial
                        _pg_fn = partial(_pg_fn, lm_head_bias = lm_head_bias)
                if entropy:
                    _pg_lay = _pg_layout
                    _pg_dev = _h.device
                    _pg_ph = _h[0, _pg_lay.tgt_pred.to(_pg_dev), :].unsqueeze(0)
                    _pg_ids = _pg_lay.flat_ids[0, _pg_lay.tgt_flat].to(_pg_dev).unsqueeze(0)
                    if _pg_raw:
                        _pg_sel = chunked_selective_log_softmax(
                            _pg_ph, _pg_ids, temperature = temperature, chunks = _pg_chunks,
                        )
                        _pg_en = _raw_logits_entropies(_pg_ph)
                    else:
                        _pg_sel, _pg_en = _hidden_logps_and_entropies(_pg_ph, _pg_ids, _pg_chunks)
                    _pg_dest = _pg_lay.tgt_rows.to(_pg_dev) * _pg_lay.L + _pg_lay.tgt_cols.to(_pg_dev)
                    _pg_grid = lambda v: torch.zeros(  # noqa: E731
                        _pg_lay.total_rows * _pg_lay.L, dtype = torch.float32, device = _pg_dev,
                    ).index_put((_pg_dest,), v[0].to(torch.float32)).view(_pg_lay.total_rows, _pg_lay.L)[:, -_pg_lay.W:]
                    _pg_lp = (_pg_grid(_pg_sel), _pg_grid(_pg_en))
                    _pg_ph = _pg_sel = _pg_en = None
                else:
                    _pg_lp = _pg_layout.extract_logps(
                        _h, lm_head, _pg_fn,
                        _pg_chunks, logit_scale_multiply, logit_scale_divide,
                        logit_softcapping, temperature,
                    )
                # GPT-OSS offload race guard
                device_synchronize()
                return _pg_lp

        if _pg_layout is not None:
            # A verify-phase OOM does not prove PrefixGrouper alone cannot fit; only one after the packed graph is freed does.
            _pg_phase_verify = False
            try:
                if not _pg_trusted:
                    # Diff vs packed logprobs: < tol_ok trusts PG; >= TOL_KILL is unsafe forever; between falls back for this shape.
                    if _pack_use and _pack_result is not None:
                        _pg_phase_verify = True
                        with torch.no_grad():
                            _pg_ref = _pg_grad_forward()
                        _pg_W2 = logits_to_keep + max_left_pad
                        # Kept pad-id EOS tokens are real: compare them too.
                        _pg_cm = create_completion_attention_mask(
                            input_ids[:, -_pg_W2:], left_pad_tokens_per_prompt, max_left_pad,
                            trainer.processing_class.pad_token_id,
                            eos_rows = pad_eos_rows,
                            real_mask = None if prompt_real_mask is None else prompt_real_mask[:, -_pg_W2:],
                        ).float()
                        _pg_a = _pg_ref[:, -_pg_W2:].float()
                        _pg_b = _pack_result.detach()[:, -_pg_W2:].float()
                        _pg_diff = float(((_pg_a - _pg_b).abs() * _pg_cm).max())
                        if UNSLOTH_ENABLE_LOGGING:
                            print(
                                f"[Unsloth] GRPO PrefixGrouper (grad) verify: sig={_pg_layout.signature} "
                                f"shared-prefix vs full-row-packed max|d|={_pg_diff:.4f}", flush = True,
                            )
                        if _pg_diff < _pg_tol_ok():
                            _pg_v = getattr(unwrapped_model, "_unsloth_prefix_grouper_grad_verified", None)
                            if not isinstance(_pg_v, dict):
                                _pg_v = {}
                            # Power-of-two envelope (per signature): an exact max re-verified nearly every step.
                            _pg_vT = 1 << (int(_pg_layout.flat_ids.shape[1]) - 1).bit_length()
                            _pg_vS = 1 << int(_pg_layout.position_ids.max()).bit_length()
                            _pg_old = _pg_v.get(_pg_layout.signature, (0, 0))
                            _pg_v[_pg_layout.signature] = (
                                max(_pg_vT, _pg_old[0]), max(_pg_vS, _pg_old[1]),
                            )
                            unwrapped_model._unsloth_prefix_grouper_grad_verified = _pg_v
                            _pg_trusted = True
                        else:
                            _pg_u = getattr(unwrapped_model, "_unsloth_prefix_grouper_grad_unsafe", None)
                            if _pg_u is None:
                                _pg_u = set()
                            if _pg_diff >= _PG_TOL_KILL:
                                _pg_u.add(_pg_layout.signature)
                                unwrapped_model._unsloth_prefix_grouper_grad_unsafe = _pg_u
                            _pg_trusted = False
                if _pg_trusted:
                    # Free the packed graph before the grad forward: holding both can OOM when PrefixGrouper alone would fit.
                    _pack_hidden = _pack_sel = _pack_result = None
                    _pack_ent = _pack_entropies = None
                    _uses_before.restore()
                    _pg_phase_verify = False   # packed freed: an OOM below is PG-alone
                    _pg_result = _pg_grad_forward(defer = _fused_route, entropy = _need_entropy)
                    if isinstance(_pg_result, tuple):
                        # 2nd item: entropies, or (fused route) deferred lm_head inputs; the 1st is then a placeholder.
                        _pg_result, _pg_second = _pg_result
                        if torch.is_tensor(_pg_second):
                            _pg_entropies = _pg_second
                        else:
                            _fused_pg = _pg_second
                        _pg_second = None
                    _pg_use = True
            except Exception as _pg_err2:
                from unsloth_zoo.out_of_memory import is_out_of_memory
                _pg_use = False
                _pg_result = _pg_entropies = None
                os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "1"
                # untrust this signature so the next batch runs the packed path again
                _pg_v = getattr(unwrapped_model, "_unsloth_prefix_grouper_grad_verified", None)
                if isinstance(_pg_v, dict):
                    _pg_v.pop(_pg_layout.signature, None)
                if is_out_of_memory(_pg_err2):
                    # Only a PrefixGrouper-alone OOM marks it unsafe; a verify-phase OOM had the packed graph resident too.
                    if not _pg_phase_verify:
                        _pg_u = getattr(unwrapped_model, "_unsloth_prefix_grouper_grad_unsafe", None)
                        if _pg_u is None:
                            _pg_u = set()
                        _pg_u.add(_pg_layout.signature)
                        unwrapped_model._unsloth_prefix_grouper_grad_unsafe = _pg_u
                    torch.cuda.empty_cache()
                if UNSLOTH_ENABLE_LOGGING:
                    print(f"[Unsloth] GRPO PrefixGrouper (grad) forward failed -> packed/padded fallback: {_pg_err2!r}", flush = True)

        if _pg_use and _pg_result is not None:
            new_logprobs = _pg_result
            if _pg_entropies is not None:
                all_entropies_list = [_pg_entropies]
            _pg_entropies = None
            zipped_inputs = []
        elif _pack_use and _pack_result is not None:
            new_logprobs = _pack_result
            if _sc_pack_head is not None:
                _sc_head_list.append(_sc_pack_head)
                # A position the packed rows did not score has no trainer head: leave it out of the term.
                _sc_ids = _sc_ids.masked_fill(~_sc_pack_cov.unsqueeze(-1), -1)
            if _need_entropy:
                all_entropies_list = [_pack_entropies]
            zipped_inputs = []
        else:
            # packing rejected/unused: drop the packed graph and index buffers before the padded loop, as for a declined PrefixGrouper layout.
            _pack_hidden = _pack_sel = _pack_result = None
            _sc_pack_head = _sc_pack_cov = None
            _pg_layout = None
            _pack_ent = _pack_entropies = None
            _fused_pack = None
            _uses_before.restore()
            if _pack_T is not None:
                _pack_keep = _pack_lengths = _pack_flat_ids = _pack_pos = _pack_psl = None
                _pack_nz_idx = _pack_within = _pack_cstart = _pack_ctgt = _pack_tgt = None
                _pack_csum = _pack_ctgt_2d = _pack_ctgt_idx = None
                _pack_h = _pack_tid = _pack_ref = _pack_cm = None

        def to_device(tensor, device, non_blocking=True):
            if tensor is None: return None
            return tensor.to(device, non_blocking=non_blocking)

        def _offload_device_module(tensor_or_device):
            # torch.cuda also covers ROCm; None (CPU, MPS) takes the pageable copy.
            device = getattr(tensor_or_device, "device", tensor_or_device)
            if device.type == "cuda": return torch.cuda
            if device.type == "xpu": return getattr(torch, "xpu", None)
            return None

        class Unsloth_Offloaded_Log_Softmax(torch.autograd.Function):
            @staticmethod
            def forward(ctx, hidden_states, lm_head, index, chunks,
                        logit_scale_multiply, logit_scale_divide,
                        logit_softcapping, temperature, lm_head_bias = None):
                detached_hidden_states = hidden_states.detach().contiguous()
                ctx.device = hidden_states.device
                ctx.copy_event = None
                # Backward runs outside autocast; the recompute must match forward.
                ctx.autocast_kwargs = dict(
                    device_type = lm_head.device.type,
                    enabled = torch.is_autocast_enabled(lm_head.device.type),
                    dtype = torch.get_autocast_dtype(lm_head.device.type),
                    cache_enabled = torch.is_autocast_cache_enabled(),
                )

                saved_hidden_states = None
                device_module = _offload_device_module(detached_hidden_states)
                if device_module is not None:
                    # Backward must wait on copy_event before the H2D reload or it races the copy.
                    try:
                        pinned_buffer = torch.empty_like(detached_hidden_states, device = "cpu", pin_memory = True)
                        if pinned_buffer is not None:
                            current_stream = device_module.current_stream(detached_hidden_states.device)
                            copy_stream = device_module.Stream(device = detached_hidden_states.device)
                            copy_stream.wait_stream(current_stream)
                            with device_module.stream(copy_stream):
                                pinned_buffer.copy_(detached_hidden_states, non_blocking = True)
                            # Keeps the GPU storage alive until the side-stream copy finishes.
                            detached_hidden_states.record_stream(copy_stream)
                            copy_event = device_module.Event()
                            copy_event.record(copy_stream)
                            saved_hidden_states = pinned_buffer
                            ctx.copy_event = copy_event
                    except (RuntimeError, OSError, AttributeError):
                        # Accelerators without pinned side-stream copies use the pageable copy below.
                        saved_hidden_states = None
                        ctx.copy_event = None
                if saved_hidden_states is None:
                    saved_hidden_states = detached_hidden_states.to("cpu", non_blocking = True)
                ctx.saved_hidden_states = saved_hidden_states
                # Free the contiguous copy before the log-softmax; record_stream blocks reuse until the D2H copy lands.
                del detached_hidden_states

                ctx.lm_head = lm_head
                ctx.lm_head_requires_grad = lm_head.requires_grad
                ctx.lm_head_bias = lm_head_bias
                ctx.bias_requires_grad = lm_head_bias is not None and lm_head_bias.requires_grad
                ctx.index = index
                ctx.args = (chunks, logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature)

                bias_kwargs = {} if lm_head_bias is None else {"lm_head_bias": lm_head_bias}
                with torch.no_grad():
                    output = chunked_hidden_states_selective_log_softmax(
                        hidden_states, lm_head, index, *ctx.args, **bias_kwargs,
                    )

                return output

            @staticmethod
            def backward(ctx, grad_output):
                if ctx.copy_event is not None:
                    device_module = _offload_device_module(ctx.device)
                    ctx.copy_event.wait(device_module.current_stream(ctx.device))
                hidden_states = to_device(ctx.saved_hidden_states, ctx.device)
                hidden_states.requires_grad_(True)

                lm_head = ctx.lm_head
                if ctx.lm_head_requires_grad:
                    # Private leaf: hooks on the real lm_head would fire here and again when the returned gradient reaches it.
                    lm_head = lm_head.detach().requires_grad_(True)
                lm_head_bias = ctx.lm_head_bias
                if ctx.bias_requires_grad:
                    lm_head_bias = lm_head_bias.detach().requires_grad_(True)
                index = ctx.index

                bias_kwargs = {} if lm_head_bias is None else {"lm_head_bias": lm_head_bias}
                with torch.enable_grad(), torch.autocast(**ctx.autocast_kwargs):
                    output = chunked_hidden_states_selective_log_softmax(
                        hidden_states, lm_head, index, *ctx.args, **bias_kwargs,
                    )

                # autograd.grad, not backward: backward writes leaf .grad, which the outer AccumulateGrad double-counts.
                inputs = [hidden_states]
                if ctx.lm_head_requires_grad:
                    inputs.append(lm_head)
                if ctx.bias_requires_grad:
                    inputs.append(lm_head_bias)
                grad_inputs = torch.autograd.grad(output, inputs, grad_output)

                return (
                    grad_inputs[0],
                    grad_inputs[1] if ctx.lm_head_requires_grad else None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    grad_inputs[-1] if ctx.bias_requires_grad else None,
                )

        def efficient_log_softmax(hidden_states, lm_head, index, chunks=32,
                                logit_scale_multiply=0.0, logit_scale_divide=0.0,
                                logit_softcapping=0.0, temperature=1, batch_size=8,
                                lm_head_bias=None):
            # Scorers that keep every chunk's logits use the offloaded scorer for long completions.
            from unsloth_zoo.rl_replacements import grpo_scorer_keeps_logits as _keeps_logits
            _plain = os.environ.get("UNSLOTH_GRPO_LOGPROB_RECOMPUTE", "0") != "1"
            _kept_set_keeps = bool(_support_kwargs) and os.environ.get("UNSLOTH_GRPO_KEPT_SET_RECOMPUTE", "1") == "0"
            # sampling_mask scoring always recomputes, and names its rows only for the forward.
            if "support_sampling_mask" not in (_support_kwargs or {}) \
                    and not ((index.shape[1] <= 1024 and batch_size <= 8) or batch_size == 1) \
                    and (_kept_set_keeps or (_plain and _keeps_logits(lm_head = lm_head))):
                return Unsloth_Offloaded_Log_Softmax.apply(
                    hidden_states, lm_head, index, chunks,
                    logit_scale_multiply, logit_scale_divide,
                    logit_softcapping, temperature, lm_head_bias,
                )
            return chunked_hidden_states_selective_log_softmax(
                hidden_states,
                lm_head,
                index,
                chunks,
                logit_scale_multiply,
                logit_scale_divide,
                logit_softcapping,
                temperature,
                lm_head_bias = lm_head_bias,
            )

        def compute_logprobs_chunk(new_hidden_states_chunk, completion_ids, input_ids_chunk):
            _refresh_lm_head()
            # Raw logits skip the matmul and scale/softcap: the model forward already applied them.
            chunks = input_ids_chunk.shape[0] * multiplier
            if _sampling_support is not None:
                _sampling_support.grid(sum(_x.shape[0] for _x in all_logprobs_list), completion_ids.shape)
            _sc_chunk_ids = _sc_head_pending = None
            if _sc_ids is not None:
                from unsloth_zoo.score_centering import grpo_topk_head_logprobs as _sc_head_logprobs
                _sc_row = sum(_x.shape[0] for _x in _sc_head_list)
                _sc_chunk_ids = _sc_ids[_sc_row : _sc_row + completion_ids.shape[0]]
                # Capture the head before _fp32_bind runs below.
                _sc_head_pending = (lm_head, lm_head_bias)
            if new_hidden_states_chunk.shape[-1] == lm_head.shape[1]:
                _fp32_bind(_need_entropy)
                if _sc_chunk_ids is not None and not _need_entropy and not _fused_route:
                    from unsloth_zoo.score_centering import grpo_fused_logps_and_head as _sc_fused
                    _sc_both = _sc_fused(
                        new_hidden_states_chunk, lm_head, completion_ids, _sc_chunk_ids,
                        logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                        lm_head_bias = lm_head_bias,
                    )
                    if _sc_both is not None:
                        _sc_head_list.append(_sc_both[1])
                        return _sc_both[0]
            if _sc_head_pending is not None:
                _sc_head_list.append(_sc_head_logprobs(
                    new_hidden_states_chunk, _sc_head_pending[0], _sc_chunk_ids, chunks,
                    logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                    lm_head_bias = _sc_head_pending[1],
                ))
                _sc_head_pending = None
            if new_hidden_states_chunk.shape[-1] == lm_head.shape[1]:
                _fp32_bind(_need_entropy)
                if _fused_route:
                    # The loss scores these rows; placeholder log-probs keep the [rows, W] layout
                    _rows = completion_ids.shape[0]
                    _row0 = sum(_x[1].shape[0] for _x in _fused_pad) // _fused_W
                    _fused_pad.append((
                        new_hidden_states_chunk.reshape(-1, new_hidden_states_chunk.shape[-1]),
                        completion_ids.reshape(-1),
                        torch.arange(_row0 * _fused_W, (_row0 + _rows) * _fused_W, device = completion_ids.device),
                    ))
                    return new_hidden_states_chunk.new_zeros(completion_ids.shape, dtype = torch.float32)
                if _need_entropy:
                    logps, entropies = _hidden_logps_and_entropies(new_hidden_states_chunk, completion_ids, chunks)
                    all_entropies_list.append(entropies)
                    return logps
                return efficient_log_softmax(
                    new_hidden_states_chunk,
                    lm_head,
                    completion_ids,
                    chunks = chunks,
                    logit_scale_multiply = logit_scale_multiply,
                    logit_scale_divide = logit_scale_divide,
                    logit_softcapping = logit_softcapping,
                    temperature = temperature,
                    batch_size = B,
                    lm_head_bias = lm_head_bias,
                )
            if _need_entropy:
                all_entropies_list.append(_raw_logits_entropies(new_hidden_states_chunk))
            return chunked_selective_log_softmax(
                new_hidden_states_chunk,
                completion_ids,
                temperature = temperature,
                chunks = chunks,
            )


        for (
            input_ids_chunk,
            attention_mask_chunk,
            vision_chunk,
            completion_ids
        ) in zipped_inputs:
                with autocaster:
                    if pixel_values is None:
                        new_hidden_states_chunk = unwrapped_model(
                            input_ids = input_ids_chunk,
                            attention_mask = attention_mask_chunk,
                            **vision_chunk,
                        ).logits

                        new_hidden_states_chunk = new_hidden_states_chunk[:, -(logits_to_keep + max_left_pad + 1): , :]
                        new_hidden_states_chunk = new_hidden_states_chunk[:, :-1, :]
                        logprobs_chunk = compute_logprobs_chunk(new_hidden_states_chunk, completion_ids, input_ids_chunk)
                    elif _no_signal:
                        logprobs_chunk = torch.zeros(completion_ids.shape, device = completion_ids.device)
                    else:
                        new_hidden_states_chunk = unwrapped_model(
                            input_ids = input_ids_chunk,
                            attention_mask = attention_mask_chunk,
                            logits_to_keep = logits_to_keep + 1,
                            **vision_chunk,
                        ).logits

                        new_hidden_states_chunk = new_hidden_states_chunk[:, :-1, :]
                        logprobs_chunk = compute_logprobs_chunk(new_hidden_states_chunk, completion_ids, input_ids_chunk)
                    # Avoids race conditions with GPT OSS offload_embbed=True; no measurable slowdown.
                    device_synchronize()
                all_logprobs_list.append(logprobs_chunk)

        if new_logprobs is None:
            new_logprobs = torch.cat(all_logprobs_list, dim=0)
            _fused_items = _fused_pad
        elif _pg_use and _pg_result is not None:
            _fused_items = [_fused_pg] if _fused_pg is not None else []
        else:
            _fused_items = list(_fused_pack) if _fused_pack else []
        _fused_pad = _fused_pack = _fused_pg = None

        def _score_deferred(items, need_entropy):
            _one = len(items) == 1
            h = (items[0][0].contiguous() if _one else torch.cat([_x[0] for _x in items])).unsqueeze(0)
            t = (items[0][1] if _one else torch.cat([_x[1] for _x in items])).unsqueeze(0)
            slots = items[0][2] if _one else torch.cat([_x[2] for _x in items])
            grid = lambda v: torch.zeros(  # noqa: E731
                total_rows * _fused_W + 1, dtype = torch.float32, device = slots.device,
            ).index_put((slots,), v[0].to(torch.float32))[:-1].view(total_rows, _fused_W)
            with autocaster:
                if need_entropy:
                    lp, en = _hidden_logps_and_entropies(h, t, total_rows * multiplier)
                    return grid(lp), grid(en)
                lp = chunked_hidden_states_selective_log_softmax(
                    h, lm_head, t, total_rows * multiplier,
                    logit_scale_multiply, logit_scale_divide, logit_softcapping, temperature,
                    lm_head_bias = lm_head_bias,
                )
            return grid(lp), None

        if _fused_items:
            from unsloth_zoo.rl_replacements import (
                grpo_fused_head_fits as _grpo_fused_head_fits,
                GRPO_FUSED_ROUTE_STATS as _fused_stats,
            )
            _refresh_lm_head()
            if not _grpo_fused_head_fits(lm_head):
                _fused_stats["head_budget"] += 1
                new_logprobs, _fused_en = _score_deferred(_fused_items, _need_entropy)
                _fused_items = None
                if _fused_en is not None:
                    all_entropies_list = [_fused_en]
                _fused_en = None

        if kept_completion_rows is not None:
            completion_mask = completion_mask * kept_completion_rows.to(
                device = completion_mask.device, dtype = completion_mask.dtype,
            )

        entropy_mask = None
        new_entropies = None
        if _need_entropy and not _fused_items:
            new_entropies = torch.cat(all_entropies_list, dim = 0)
            if _entropy_mask_on:
                # TRL's own method per version, but multi-process TRL < 0.24 pads the gather so an empty rank cannot hang it.
                entropy_mask = _grpo_high_entropy_mask(
                    trainer, new_entropies.detach(), completion_mask, 1 - _entropy_quantile,
                    sample_weight = kwargs.get("sample_weight", None),
                )
                kwargs["entropy_mask"] = entropy_mask

        # DeepSpeed, no scaler: undo training_step's 1/GAS (transformers >= 5.19 skips it if loss_is_scaled_for_ga).
        upstream_scale = None
        if trainer.accelerator.scaler is None and getattr(trainer, "is_deepspeed_enabled", False):
            import transformers as _unsloth_transformers
            loss_is_scaled_for_ga = None
            if hasattr(_unsloth_transformers.Trainer, "loss_is_scaled_for_ga"):
                loss_is_scaled_for_ga = getattr(trainer, "loss_is_scaled_for_ga", None)
            if loss_is_scaled_for_ga is None:
                loss_is_scaled_for_ga = getattr(trainer, "compute_loss_func", None) is not None
            upstream_scale = 1.0
            if not loss_is_scaled_for_ga:
                upstream_scale = float(kwargs.get("current_gradient_accumulation_steps", 1))

        if _old_from_new:
            from unsloth_zoo.rl_replacements import grpo_old_logps_from_new as _grpo_old_logps_from_new
            old_logps = _grpo_old_logps_from_new(new_logprobs)
            if _store_old:
                from unsloth_zoo.rl_replacements import grpo_old_logps_store as _grpo_old_logps_store
                trainer._unsloth_grpo_stored_old_logps = _grpo_old_logps_store(
                    old_logps, _row_keep, _full_rows if _row_keep is not None else None,
                )
                if pad_eos_rows is not None:
                    # Scored with the EOS slot kept: later num_iterations passes must keep it too.
                    trainer._unsloth_grpo_stored_old_logps._unsloth_grpo_covers_eos = True
                if prompt_real_mask is not None:
                    # Later num_iterations passes get these back as old_logps: they keep this layout.
                    trainer._unsloth_grpo_stored_old_logps._unsloth_grpo_prompt_from_mask = True
        _rollout_unscored = None
        if _rollout_logps_as_old:
            old_logps, _rollout_unscored = grpo_rollout_old_fill_unscored(old_logps, new_logprobs)
            # grpo_compute_loss then clamps log(pi_theta / pi_rollout) to [-20, 20] like verl.
            kwargs["rollout_logps_as_old"] = True
        _rs_keep = None
        _rs_fixed_full = None
        if _rs_fixed_keep is not None:
            _rs_fixed_full = _rs_fixed_keep.to(completion_mask.device)
            _rs_keep = _rs_fixed_full if _row_keep is None else _rs_fixed_full.index_select(0, _row_keep.to(completion_mask.device))
            if _rs_keep.shape != completion_mask.shape:
                raise ValueError("Unsloth: UNSLOTH_GRPO_ROLLOUT_RS_NORMALIZE=retained cannot line up the buffered old-policy logprobs with the completion mask.")
        elif kwargs.get("rollout_rs", None) is not None and old_logps is not None and old_logps.shape == completion_mask.shape:
            _rs_log_ratio = None
            if _rollout_logps_as_old:
                _rs_log_ratio = new_logprobs.detach() - old_logps
            elif trainer.use_vllm and sampling_per_token_logps is not None and kwargs.get("vllm_importance_sampling_correction", False):
                _rs_log_ratio = old_logps - sampling_per_token_logps
            if _rs_log_ratio is not None:
                from unsloth_zoo.rl_replacements import grpo_rollout_rs_keep as _grpo_rollout_rs_keep
                _rs_keep = _grpo_rollout_rs_keep(_rs_log_ratio, completion_mask, kwargs["rollout_rs"])
        if _rs_retained and _rs_keep is not None:
            # The loss, its normaliser, the IS metrics and the entropy bonus must share one keep decision.
            kwargs["rollout_rs_keep"] = _rs_keep
        _fused_done = False
        if _fused_items:
            from unsloth_zoo.rl_replacements import grpo_fused_policy_loss as _grpo_fused_policy_loss
            _fused_ent_w = None
            if _entropy_bonus_on:
                _fused_ent_w = _grpo_entropy_bonus_weights(
                    completion_mask, None, _entropy_coef, kwargs, training = _training,
                )
            try:
                with autocaster:
                    loss, completion_length, mean_kl, delta, flat_is_ratio, coef_1, new_logprobs, new_entropies = _grpo_fused_policy_loss(
                        _fused_items, lm_head, lm_head_bias, total_rows, _fused_W,
                        old_logps, ref_logps, sampling_per_token_logps, completion_input_ids, completion_mask,
                        advantages, trainer.beta, trainer.accelerator.scaler, kwargs, upstream_scale, _fused_ent_w,
                        temperature, logit_scale_multiply, logit_scale_divide, logit_softcapping,
                        return_entropies = True,
                    )
                _fused_done = True
            except RuntimeError as _fused_err:
                from unsloth_zoo.out_of_memory import is_out_of_memory
                if not is_out_of_memory(_fused_err):
                    raise
                # Rescore after the handler, so the failed call's traceback and its buffers are freed first.
                _fused_stats["oom"] += 1
            if not _fused_done:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                new_logprobs, new_entropies = _score_deferred(_fused_items, _entropy_bonus_on)
            _fused_items = _fused_ent_w = None
        if _adaptive_entropy and _training and new_entropies is not None and new_entropies.shape == completion_mask.shape:
            from unsloth_zoo.rl_replacements import grpo_adaptive_entropy_update as _grpo_adaptive_entropy_update
            _grpo_adaptive_entropy_update(
                trainer, new_entropies, completion_mask if entropy_mask is None else completion_mask * entropy_mask,
                sample_weight = kwargs.get("sample_weight", None),
            )
        # TRL's `entropy` metric, from already-scored entropies; compute_loss pops it.
        trainer._unsloth_grpo_entropy_mean = None
        if new_entropies is not None and new_entropies.shape == completion_mask.shape:
            with torch.no_grad():
                _ent_mask = completion_mask.to(device = new_entropies.device, dtype = torch.float32)
                trainer._unsloth_grpo_entropy_mean = (
                    (new_entropies.detach().to(torch.float32) * _ent_mask).sum() / _ent_mask.sum().clamp(min = 1.0)
                )
        _loss_sampling_logps = sampling_per_token_logps
        if _rollout_logps_as_old and _sampler_kl_coef != 0.0 and _rollout_unscored is not None:
            # NaN marks tokens the rollout left unscored, so the sampler KL skips them.
            _loss_sampling_logps = old_logps.masked_fill(_rollout_unscored, float("nan"))
        _sc_correction = None
        if _sc_ids is not None and not _fused_done:
            _sc_correction = grpo_score_centering_term(
                trainer, kwargs, _sc_head_list, _sc_ids, _sc_logps, completion_mask, _rollout_logps_as_old, _training,
            )
        _sc_head_list = None
        if not _fused_done:
            with autocaster:
                loss, completion_length, mean_kl, delta, flat_is_ratio, coef_1 = UnslothEfficientGRPO.apply(
                    new_logprobs,
                    old_logps,
                    ref_logps,
                    _loss_sampling_logps,
                    lm_head,
                    completion_input_ids,
                    completion_mask,
                    advantages,
                    trainer.beta,
                    trainer.accelerator.scaler,
                    1,
                    kwargs,
                    upstream_scale,
                    *(() if _sc_correction is None else (_sc_correction,)),
                )
        _rollout_stats_args = None
        _rollout_stats_kwargs = {}
        _rollout_bucket_args = None
        if _rollout_logps_as_old:
            # Unclamped log(pi_theta / pi_rollout) for the KL diagnostics; the loss ratio is clamped to [-20, 20].
            _raw_log_ratio = new_logprobs.detach().to(torch.float64) - old_logps.detach().to(torch.float64)
            if _raw_log_ratio.shape != completion_mask.shape:
                _raw_log_ratio = torch.log(coef_1.detach().to(torch.float64))
            delta, flat_is_ratio = grpo_rollout_as_old_ratio_metrics(coef_1, completion_mask, _raw_log_ratio)
            if _rs_keep is not None and flat_is_ratio is not None:
                # Rejected tokens get IS weight 0, so rejected_frac counts them and ESS drops them.
                flat_is_ratio = torch.where(_rs_keep, flat_is_ratio, torch.zeros_like(flat_is_ratio))
            if _rollout_metrics_on and flat_is_ratio is not None:
                _log_ratio = torch.nan_to_num(_raw_log_ratio, nan = 0.0, posinf = 670.0, neginf = -670.0)
                _log_ratio = torch.where(completion_mask.to(torch.bool), _log_ratio, torch.zeros_like(_log_ratio))
                if _rollout_unscored is not None:
                    # Unscored tokens carry no mismatch information: NaN leaves them out of the sums.
                    _log_ratio = torch.where(_rollout_unscored, torch.full_like(_log_ratio, float("nan")), _log_ratio)
                # An overflowed ratio is capped (finite squares) so ESS tends to its 1 / N limit, not nan.
                _ess_weights = torch.clamp(flat_is_ratio.to(torch.float64), max = 1e100)
                _rollout_stats_args = (_log_ratio, torch.zeros_like(_log_ratio), completion_mask, _ess_weights)
                _rollout_stats_kwargs = {"logps": False}
                if new_logprobs.shape == completion_mask.shape and old_logps.shape == completion_mask.shape:
                    _bucket_mask = completion_mask.to(torch.bool)
                    if _rollout_unscored is not None:
                        _bucket_mask = _bucket_mask & ~_rollout_unscored
                    _rollout_bucket_args = (new_logprobs, old_logps, _bucket_mask, new_entropies)
        elif (
            _rollout_metrics_on and old_logps is not None and sampling_per_token_logps is not None
            and flat_is_ratio is not None and flat_is_ratio.numel() > 0
        ):
            _rollout_stats_args = (old_logps, sampling_per_token_logps, completion_mask, flat_is_ratio)
            _rollout_stats_kwargs = {
                "clip_max": kwargs.get("vllm_importance_sampling_clip_max", None),
                "clip_min": kwargs.get("vllm_importance_sampling_clip_min", None),
            }
            if old_logps.shape == sampling_per_token_logps.shape == completion_mask.shape:
                _rollout_bucket_args = (old_logps, sampling_per_token_logps, completion_mask, new_entropies)
        if _rollout_stats_args is not None:
            from unsloth_zoo.rl_replacements import (
                grpo_rollout_mismatch_stats as _grpo_rollout_mismatch_stats,
                grpo_rollout_mismatch_metrics as _grpo_rollout_mismatch_metrics,
                grpo_rollout_bucket_stats as _grpo_rollout_bucket_stats,
                grpo_rollout_bucket_metrics as _grpo_rollout_bucket_metrics,
                grpo_rollout_stats_reduce as _grpo_rollout_stats_reduce,
                grpo_warn_rollout_mismatch as _grpo_warn_rollout_mismatch,
            )
            _rollout_stats = _grpo_rollout_mismatch_stats(*_rollout_stats_args, **_rollout_stats_kwargs)
            # Appended bucket sums pool as sums; zeros keep the gather length equal.
            _n_mismatch = _rollout_stats.numel()
            if _rollout_bucket_args is not None:
                _bucket_stats = _grpo_rollout_bucket_stats(*_rollout_bucket_args)
            else:
                _bucket_stats = torch.zeros(10, dtype = torch.float64)
            _rollout_stats = torch.cat([_rollout_stats, _bucket_stats.to(_rollout_stats.device)])
            _rollout_gather = getattr(getattr(trainer, "accelerator", None), "gather", None)
            if _rollout_gather is not None:
                _rollout_stats = _rollout_gather(_rollout_stats.reshape(1, -1)).reshape(-1, _rollout_stats.numel())
            else:
                _rollout_stats = _rollout_stats.reshape(1, -1)
            _rollout_stats = _grpo_rollout_stats_reduce(_rollout_stats)
            _metrics = trainer._metrics
            _bucket = "train" if _training else "eval"
            if "train" in _metrics:
                _metrics = _metrics[_bucket]
            # Pool sums since the last log, not average ratios; TRL's log() clears _metrics, restarting the window.
            _rollout_acc = getattr(trainer, "_unsloth_rollout_mismatch_stats", None)
            if not isinstance(_rollout_acc, dict):
                _rollout_acc = {}
                trainer._unsloth_rollout_mismatch_stats = _rollout_acc
            _prev = _rollout_acc.get(_bucket)
            if _prev is not None and "sampling/rollout_kl_k1/mean" in _metrics:
                _prev = _prev.to(_rollout_stats.device)
                _rollout_stats = _grpo_rollout_stats_reduce(torch.stack([_prev, _rollout_stats]))
            _rollout_acc[_bucket] = _rollout_stats.detach()
            _mismatch_metrics = _grpo_rollout_mismatch_metrics(_rollout_stats[:_n_mismatch])
            for _name, _value in _mismatch_metrics.items():
                _metrics[_name] = [_value]
            if _training:
                _grpo_warn_rollout_mismatch(trainer, _mismatch_metrics)
            for _name, _value in _grpo_rollout_bucket_metrics(_rollout_stats[_n_mismatch:]).items():
                _metrics[_name] = [_value]
        if _entropy_bonus_on and not _fused_done:
            # (the fused loss already carries the entropy bonus)
            _entropy_weights = _grpo_entropy_bonus_weights(
                completion_mask * _rs_keep.to(completion_mask.dtype) if (_rs_retained and _rs_keep is not None) else completion_mask,
                entropy_mask, _entropy_coef, kwargs, training = _training,
            )
            if _rs_keep is not None:
                # Rejected tokens leave the entropy bonus as in verl; by default its normaliser still counts them.
                _entropy_weights = torch.where(_rs_keep.to(_entropy_weights.device), _entropy_weights, 0.0)
            _scaler = trainer.accelerator.scaler
            loss = loss + _UnslothGRPOEntropyBonus.apply(
                new_entropies, _entropy_weights.to(new_entropies.device),
                _scaler.get_scale() if _scaler is not None else 1.0, upstream_scale,
            )
        if _no_signal:
            from unsloth_zoo.rl_replacements import grpo_zero_gradient_loss as _grpo_zero_gradient_loss
            torch.set_grad_enabled(True)
            _refresh_lm_head()
            with autocaster:
                loss = loss + _grpo_zero_gradient_loss(
                    unwrapped_model, lm_head, lm_head_bias, input_ids, pictures = pixel_values is not None,
                ).to(loss.device)
    finally:
        if _manual_ddp_token is not None:
            _GRPO_MANUAL_DDP.reset(_manual_ddp_token)
        if _no_signal:
            torch.set_grad_enabled(True)
        if _unsloth_prior_hidden_states is None:
            os.environ.pop("UNSLOTH_RETURN_HIDDEN_STATES", None)
        else:
            os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = _unsloth_prior_hidden_states

    # Force logits (not hidden states) again or output is gibberish.
    os.environ["UNSLOTH_RETURN_HIDDEN_STATES"] = "0"

    if _row_keep is not None:
        # Metrics cover every row: dropped rows use ratio 1, and nan IS values without pi_old.
        from unsloth_zoo.rl_replacements import grpo_zero_advantage_expand as _expand
        _dropped = torch.ones(_full_rows, dtype = torch.bool, device = _row_keep.device)
        _dropped[_row_keep] = False
        _dropped = _dropped.nonzero().squeeze(1)
        _is_metric = (
            torch.is_tensor(delta) and delta.dim() == 2 and delta.shape[0] == _row_keep.numel()
            and torch.is_tensor(flat_is_ratio) and flat_is_ratio.shape == delta.shape
        )
        if _is_metric:
            delta = _expand(_row_keep, _full_rows, delta, float("nan"))
            flat_is_ratio = _expand(_row_keep, _full_rows, flat_is_ratio, float("nan"))
            if _full["old"] is not None and _full["sampling"] is not None:
                from unsloth_zoo.rl_replacements import grpo_compute_loss as _grpo_compute_loss_eager
                _pick = lambda x: x.index_select(0, _dropped.to(x.device))
                _kw = {k: v for k, v in kwargs.items() if k not in ("full_batch_rows", "full_batch_tokens", "sample_weight", "rollout_rs_keep")}
                if _rs_fixed_full is not None:
                    _kw["rollout_rs_keep"] = _pick(_rs_fixed_full)
                with torch.no_grad():
                    _out = _grpo_compute_loss_eager(
                        None, _pick(_full["old"]), _pick(_full["old"]), _pick(_full["sampling"]),
                        _pick(_full["ids"]), _pick(_full["mask"]), 0.0, _pick(_full["advantages"]), **_kw,
                    )
                _d_delta, _d_ratio = _out[3], _out[4]
                # Stored pi_old is NaN for these rows: keep them unscored.
                _unscored = torch.isnan(_pick(_full["old"])).all(dim = -1, keepdim = True)
                if bool(_unscored.any()):
                    _d_delta = _d_delta.masked_fill(_unscored.to(_d_delta.device), float("nan"))
                    _d_ratio = _d_ratio.masked_fill(_unscored.to(_d_ratio.device), float("nan"))
                delta = delta.index_copy(0, _dropped.to(delta.device), _d_delta.to(delta.dtype))
                flat_is_ratio = flat_is_ratio.index_copy(0, _dropped.to(flat_is_ratio.device), _d_ratio.to(flat_is_ratio.dtype))
        coef_1 = _expand(_row_keep, _full_rows, coef_1, 1.0)
        completion_mask = _full["mask"]
        completion_length = completion_mask.to(torch.float32).sum(1).mean()

    return loss, completion_length, mean_kl, delta, flat_is_ratio, coef_1, completion_mask
pass
RL_REPLACEMENTS["grpo_accumulated_loss"] = grpo_accumulated_loss

from .dataset_utils import sft_prepare_dataset
RL_REPLACEMENTS["sft_prepare_dataset"] = sft_prepare_dataset


def _distillation_project_logits(
    hidden_states,
    lm_head,
    lm_head_bias = None,
    logit_scale: float = 1.0,
    logit_softcapping: float = 0.0,
):
    """hidden_states @ lm_head.T plus the model config's logit scale (Cohere) and softcapping (Gemma)."""
    hidden_states = hidden_states.to(device = lm_head.device, dtype = lm_head.dtype)
    logits = (hidden_states @ lm_head.t()).float()
    if lm_head_bias is not None:
        logits = logits + lm_head_bias.float()
    if logit_scale != 1.0:
        logits = logits * logit_scale
    if logit_softcapping is not None and logit_softcapping != 0.0:
        logits = logit_softcapping * torch.tanh(logits / logit_softcapping)
    return logits


def _distillation_generalized_jsd(student_log_probs, teacher_log_probs, beta: float):
    """beta 0: forward KL, 1: reverse KL, between: generalized JSD. F.kl_div(input, target) is KL(target || input)."""
    if beta == 0.0:
        return torch.nn.functional.kl_div(
            student_log_probs, teacher_log_probs, reduction = "none", log_target = True,
        )
    if beta == 1.0:
        return torch.nn.functional.kl_div(
            teacher_log_probs, student_log_probs, reduction = "none", log_target = True,
        )
    beta_t = torch.tensor(beta, dtype = student_log_probs.dtype, device = student_log_probs.device)
    mixture_log_probs = torch.logsumexp(
        torch.stack([
            student_log_probs + torch.log1p(-beta_t),
            teacher_log_probs + torch.log(beta_t),
        ]),
        dim = 0,
    )
    kl_teacher = torch.nn.functional.kl_div(
        mixture_log_probs, teacher_log_probs, reduction = "none", log_target = True,
    )
    kl_student = torch.nn.functional.kl_div(
        mixture_log_probs, student_log_probs, reduction = "none", log_target = True,
    )
    return beta_t * kl_teacher + (1 - beta_t) * kl_student


def _distillation_log_mix(delta, beta: float, onemb: float):
    """log((1 - b) + b exp(delta)) with onemb = 1 - b passed separately; exactly 0 at delta = 0."""
    u = torch.expm1(delta.clamp_max(80.0)) * beta
    lse = torch.logaddexp(delta + math.log(beta), torch.full_like(delta, math.log(onemb)))
    return torch.where((delta <= 80.0) & (u >= -0.5), torch.log1p(u), lse)


def _distillation_jsd_rows(student_logits, teacher_logits, beta: float):
    """Per-row generalized JSD, its closed-form gradient dz in the student logits, and the student entropy."""
    ls = student_logits - torch.logsumexp(student_logits, dim = -1, keepdim = True)
    lt = teacher_logits - torch.logsumexp(teacher_logits, dim = -1, keepdim = True)
    p = ls.exp()
    entropy = -(p * ls).sum(-1)
    if beta == 0.0:
        q = lt.exp()
        return (q * (lt - ls)).sum(-1), p - q, entropy
    if beta == 1.0:
        d = ls - lt
        rs = (p * d).sum(-1, keepdim = True)
        return rs.squeeze(-1), p * (d - rs), entropy
    delta = lt - ls
    d = -_distillation_log_mix(delta, beta, 1.0 - beta)
    t_term = (lt.exp() * -_distillation_log_mix(-delta, 1.0 - beta, beta)).sum(-1)
    rs = (p * d).sum(-1, keepdim = True)
    row = beta * t_term + (1.0 - beta) * rs.squeeze(-1)
    return row, (1.0 - beta) * p * (d - rs), entropy


def _distillation_jsd_chunk(
    student_hidden_states, student_lm_head, student_lm_head_bias,
    teacher_hidden_states, teacher_lm_head, teacher_lm_head_bias,
    valid, divisor,
    student_logit_scale, student_final_logit_softcapping,
    teacher_logit_scale, teacher_final_logit_softcapping,
    beta, temperature, grad_scale,
):
    """Positional order is the argnums order: student hidden states, then head, then bias."""
    student_logits = _distillation_project_logits(
        student_hidden_states, student_lm_head, student_lm_head_bias,
        student_logit_scale, student_final_logit_softcapping,
    )
    # The teacher is a fixed target; no_grad matters for direct callers outside grad_and_value.
    with torch.no_grad():
        teacher_logits = _distillation_project_logits(
            teacher_hidden_states, teacher_lm_head, teacher_lm_head_bias,
            teacher_logit_scale, teacher_final_logit_softcapping,
        )

    # Distillation temperature, not the sampling one; there is no T**2 rescale.
    if temperature != 1.0:
        student_logits = student_logits / temperature
        teacher_logits = teacher_logits / temperature

    # Reduce on STUDENT head's device (grads accumulate there); accelerate may split heads.
    if teacher_logits.device != student_logits.device:
        teacher_logits = teacher_logits.to(student_logits.device)
    if valid.device != student_logits.device:
        valid = valid.to(student_logits.device)

    # Closed-form dz: log_softmax's backward leaves ~1e-8 at student == teacher, which Adam amplifies.
    row, dz, per_token_entropy = _distillation_jsd_rows(student_logits.detach(), teacher_logits.detach(), beta)
    # fp32 before dividing: an fp16 1 / divisor underflows past 2**24 rows.
    valid = valid.to(torch.float32)
    loss = (row * valid).sum() / divisor
    weight = (dz * valid.unsqueeze(-1) / divisor).detach()
    surrogate = (weight * student_logits).sum()
    objective = loss.detach() + (surrogate - surrogate.detach())
    return objective * grad_scale, (loss, (per_token_entropy * valid).sum())
pass


# Dynamo's trace rules lack grad_and_value_impl (GB0149); fused_losses.cross_entropy_loss registers it too.
try:
    from torch._dynamo.trace_rules import manual_torch_name_rule_map as _trace_map
    from torch._dynamo.variables.higher_order_ops import FunctorchHigherOrderVariable as _FHOV
    _key = "torch._functorch.eager_transforms.grad_and_value_impl"
    if _key not in _trace_map:
        _trace_map[_key] = _FHOV
        torch._dynamo.trace_rules.get_torch_obj_rule_map.cache_clear()
except Exception:
    pass

_DISTILLATION_JSD_GRAD_FNS = {}


def _distillation_jsd_grad_fn(argnums):
    """Not lru_cache: the compiler copies decorators into generated trainers without import functools."""
    cached = _DISTILLATION_JSD_GRAD_FNS.get(argnums)
    if cached is not None:
        return cached
    eager = torch.func.grad_and_value(
        _distillation_jsd_chunk, argnums = argnums, has_aux = True,
    )
    # dynamic = False because the caller pads every chunk to exactly chunk_size.
    compiled = _maybe_compile(
        dynamic = False, fullgraph = True, options = torch_compile_options,
    )(eager)
    _DISTILLATION_JSD_GRAD_FNS[argnums] = compiled
    return compiled
pass


# Keeps lru_cache's cache_clear for callers that need a fresh compile.
_distillation_jsd_grad_fn.cache_clear = _DISTILLATION_JSD_GRAD_FNS.clear


class _UnslothDistillationJSD(torch.autograd.Function):
    # All Unsloth Zoo code licensed under AGPL3
    """Differentiates in forward: checkpointing would recompute each chunk's costly projection in backward."""

    @staticmethod
    def forward(
        ctx,
        student_hidden_states, teacher_hidden_states,
        student_lm_head, teacher_lm_head,
        completion_mask, beta, chunk_size, num_items_in_batch,
        student_lm_head_bias, teacher_lm_head_bias,
        student_logit_scale, teacher_logit_scale,
        student_final_logit_softcapping, teacher_final_logit_softcapping,
        temperature, scaling,
    ):
        flat_student = student_hidden_states.reshape(-1, student_hidden_states.shape[-1])
        flat_teacher = teacher_hidden_states.reshape(-1, teacher_hidden_states.shape[-1])
        # The mask may be on another device, and indexing rejects an index from another device.
        valid = completion_mask.reshape(-1).to(flat_student.device) != 0
        n_valid = valid.sum()

        # trailing masked chunks are skipped; argsort keeps shapes static, unlike flat_student[valid].
        order = valid.to(torch.int8).argsort(descending = True, stable = True)
        flat_student = flat_student[order]
        # The teacher may sit on another device, so move the order, not its hidden states.
        flat_teacher = flat_teacher[order.to(flat_teacher.device)]
        sorted_valid = valid[order]

        # At least one chunk always runs: a fully masked batch must reach every trainable parameter or grad sync hangs.
        n_padded = int(max(1, -(-int(n_valid) // chunk_size)) * chunk_size)
        # Pad to whole chunks so the compiled region sees one static shape; padding rows carry valid = 0.
        n_rows = flat_student.shape[0]
        if n_rows < n_padded:
            pad = n_padded - n_rows
            flat_student = torch.cat([flat_student, flat_student.new_zeros(pad, flat_student.shape[-1])])
            flat_teacher = torch.cat([flat_teacher, flat_teacher.new_zeros(pad, flat_teacher.shape[-1])])
            sorted_valid = torch.cat([sorted_valid, sorted_valid.new_zeros(pad)])

        if num_items_in_batch is None:
            # A fully masked batch must reduce to a finite zero, not 0 / 0.
            divisor = n_valid.clamp(min = 1).to(torch.float32)
        else:
            if isinstance(num_items_in_batch, torch.Tensor):
                divisor = num_items_in_batch.to(device = flat_student.device, dtype = torch.float32)
            else:
                divisor = torch.tensor(
                    float(num_items_in_batch), device = flat_student.device, dtype = torch.float32,
                )
            # A supplied count is zero when the whole global batch is masked; 0 / 0 would poison the optimizer state.
            divisor = divisor.clamp(min = 1.0)

        head_needs_grad = student_lm_head.requires_grad
        bias_needs_grad = student_lm_head_bias is not None and student_lm_head_bias.requires_grad
        # A frozen head with a trainable bias is a real configuration (bias-only tuning, LoRA bias = "all").
        argnums = (0,) + ((1,) if head_needs_grad else ()) + ((2,) if bias_needs_grad else ())
        # grads[i] answers to argnums[i], so the bias is not always at index 2.
        head_position = argnums.index(1) if head_needs_grad else None
        bias_position = argnums.index(2) if bias_needs_grad else None
        grad_fn = _distillation_jsd_grad_fn(argnums)

        grad_hidden = torch.zeros_like(flat_student)
        grad_head = torch.zeros_like(student_lm_head) if head_needs_grad else None
        grad_bias = torch.zeros_like(student_lm_head_bias) if bias_needs_grad else None

        loss = flat_student.new_zeros((), dtype = torch.float32)
        entropy_sum = flat_student.new_zeros((), dtype = torch.float32)
        # Scale before differentiation: an unscaled saved FP16 gradient underflows before GradScaler's backward.
        grad_scale = loss.new_tensor(scaling)
        ctx.scaling = scaling

        for start in range(0, n_padded, chunk_size):
            stop = start + chunk_size
            grads, (_, (chunk_loss, chunk_entropy)) = grad_fn(
                flat_student[start : stop], student_lm_head, student_lm_head_bias,
                flat_teacher[start : stop], teacher_lm_head, teacher_lm_head_bias,
                sorted_valid[start : stop].to(flat_student.dtype), divisor,
                student_logit_scale, student_final_logit_softcapping,
                teacher_logit_scale, teacher_final_logit_softcapping,
                beta, temperature, grad_scale,
            )
            grad_hidden[start : stop] = grads[0]
            if head_position is not None:
                grad_head.add_(grads[head_position])
            if bias_position is not None:
                grad_bias.add_(grads[bias_position])
            loss = loss + chunk_loss
            entropy_sum = entropy_sum + chunk_entropy
        pass

        # Undo the packing; padding rows have no counterpart in the caller's tensor.
        grad_hidden = grad_hidden[: n_rows]
        unsorted = torch.zeros_like(grad_hidden)
        unsorted[order] = grad_hidden

        ctx.save_for_backward(
            unsorted.reshape(student_hidden_states.shape),
            grad_head if grad_head is not None else flat_student.new_zeros(0),
            grad_bias if grad_bias is not None else flat_student.new_zeros(0),
        )
        ctx.mark_non_differentiable(entropy_sum, n_valid)
        return loss, entropy_sum, n_valid

    @staticmethod
    def backward(ctx, grad_output, _grad_entropy, _grad_n_valid):
        grad_hidden, grad_head, grad_bias = ctx.saved_tensors
        grad_output = grad_output / ctx.scaling
        # An empty saved tensor means that input was not trainable.
        return (
            grad_output * grad_hidden,
            None,
            grad_output * grad_head if grad_head.numel() != 0 else None,
            None, None, None, None, None,
            grad_output * grad_bias if grad_bias.numel() != 0 else None,
            None, None, None, None, None, None, None,
        )
pass


def distillation_chunked_jsd(
    student_hidden_states,
    teacher_hidden_states,
    student_lm_head,
    teacher_lm_head,
    completion_mask,
    beta: float = 0.5,
    chunk_size: int = 256,
    num_items_in_batch = None,
    student_lm_head_bias = None,
    teacher_lm_head_bias = None,
    student_logit_scale: float = 1.0,
    teacher_logit_scale: float = 1.0,
    student_final_logit_softcapping: float = 0.0,
    teacher_final_logit_softcapping: float = 0.0,
    temperature: float = 1.0,
    scaler = None,
):
    """Chunked JSD; num_items_in_batch is the global valid token count; returns unscaled loss and raw local sums."""
    return _UnslothDistillationJSD.apply(
        student_hidden_states, teacher_hidden_states,
        student_lm_head, teacher_lm_head,
        completion_mask, beta, chunk_size, num_items_in_batch,
        student_lm_head_bias, teacher_lm_head_bias,
        student_logit_scale, teacher_logit_scale,
        student_final_logit_softcapping, teacher_final_logit_softcapping,
        temperature, scaler.get_scale() if scaler is not None else 1.0,
    )
pass
RL_REPLACEMENTS["distillation_chunked_jsd"] = distillation_chunked_jsd
