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

"""Score centering for training-inference mismatch (arXiv 2609.20807) on GRPO loss_type="reinforce".

Opt-in with UNSLOTH_GRPO_SCORE_CENTERING=k (1 / on = 32). The colocated vLLM engine returns its
top-k log-probs per generated token (the head H). The per-token term added to the REINFORCE loss is
A * sum_H sg[q w(p / q) - alpha p] log p, with alpha = rho w(1 / rho) and
rho = (1 - q(H)) / (1 - p(H)): the sampler tail is modeled as the trainer tail rescaled to the
sampler's tail mass, so only the k head log-probs of the trainer are needed. Same estimator as verl
`score_centering_correction` and miles `score_centering_loss`.

Rows are matched to their rollout by content (prompt + completion token ids, pad ids dropped), as
routing replay does, so any batch reordering still finds its head. Each generate call's head is placed
at its own generated tokens: a multi-turn tool row (or a carried partial rollout) holds several calls,
each one keyed by its own prompt (the row up to that turn). A token with no record gets no correction
(plain IS REINFORCE); a row with none at all is counted in `score_centering_stats()`.
"""

__all__ = [
    "SCORE_CENTERING_ENV",
    "score_centering_top_k",
    "score_centering_weight_fn",
    "score_centering_correction",
    "grpo_topk_head_logprobs",
    "grpo_fused_logps_and_head",
    "record_rollout_topk",
    "wrap_vllm_generate_topk",
    "lookup_rollout_topk",
    "align_topk_with_mask",
    "score_centering_stats",
    "reset_score_centering",
    "pause_score_centering_record",
]

import functools
import hashlib
import itertools
import math
import operator
import os
import warnings
from collections import OrderedDict

import numpy
import torch

SCORE_CENTERING_ENV = "UNSLOTH_GRPO_SCORE_CENTERING"
_DEFAULT_TOP_K = 32
# Rollouts kept for lookup: the current one plus one older (a late consumer of a split rollout).
_MAX_ROLLOUTS = 2
# Generate calls one rollout takes before a new one starts (tool turns, chunked generation). With no training
# lookup in between (centering refused, plain inference) the store would otherwise grow without bound.
_MAX_RECORD_CALLS = 32
_GET_LOGPROB = operator.attrgetter("logprob")
_GET_RANK = operator.attrgetter("rank")


def score_centering_top_k():
    """Head size k from UNSLOTH_GRPO_SCORE_CENTERING: 0 = off, 1 / true / on = 32, an integer >= 2 = k."""
    value = os.environ.get(SCORE_CENTERING_ENV, "0").strip().lower()
    if value in ("", "0", "false", "off", "no"):
        return 0
    if value in ("1", "true", "on", "yes"):
        return _DEFAULT_TOP_K
    try:
        k = int(value)
    except ValueError:
        raise ValueError(f"Unsloth: {SCORE_CENTERING_ENV} must be 0, 1 or a head size k >= 2, got {value!r}.")
    if k < 2:
        raise ValueError(f"Unsloth: {SCORE_CENTERING_ENV} head size must be >= 2, got {k}.")
    return k


def score_centering_weight_fn(mode, clip_min = None, clip_max = None):
    """Token-level IS rule as a function of a ratio, shared by the head and the sampled token.

    mode is vllm_importance_sampling_mode: "*_truncate" clamps (TIS), "*_mask" zeros ratios outside
    [clip_min, clip_max] (IcePop), None gives weight 1. verl `score_centering_weight_fn` applies the
    token rule to the head for sequence-level IS too; so does this.
    """
    if mode is None:
        return torch.ones_like
    mode = str(mode)
    if mode.endswith("_truncate"):
        if clip_min is None and clip_max is None:
            return torch.ones_like
        return lambda ratio: torch.clamp(ratio, min = clip_min, max = clip_max)
    if mode.endswith("_mask"):
        low = -math.inf if clip_min is None else float(clip_min)
        high = math.inf if clip_max is None else float(clip_max)
        return lambda ratio: torch.where((ratio >= low) & (ratio <= high), ratio, torch.zeros_like(ratio))
    raise ValueError(f"Unsloth: unknown vLLM importance sampling mode {mode!r} for score centering.")


def score_centering_correction(train_head_logps, sampler_head_logps, weight_fn, head_mask = None, eps = 1e-6):
    """Per-token centering term sum_H sg[q w - alpha p] log p and the head masses.

    train_head_logps: [..., k] trainer full-vocabulary log-probs at the head ids (with gradient).
    sampler_head_logps: [..., k] sampler log-probs at the same ids. head_mask: [..., k] bool, False for
    missing slots (no record, or fewer than k entries). Returns (correction [...], q_mass, p_mass), the
    masses detached. When the head covers the vocabulary only the gradient is meaningful (as in verl).
    """
    # float32 at least (verl casts to float32); float64 inputs stay float64 for oracles.
    dtype = torch.promote_types(train_head_logps.dtype, torch.float32)
    train_head_logps = train_head_logps.to(dtype)
    sampler_head_logps = sampler_head_logps.to(dtype)
    if head_mask is None:
        head_mask = torch.ones(train_head_logps.shape, dtype = torch.bool, device = train_head_logps.device)
    head_mask = head_mask & torch.isfinite(train_head_logps)
    with torch.no_grad():
        p = torch.where(head_mask, train_head_logps.exp(), 0.0)
        q_valid = head_mask & torch.isfinite(sampler_head_logps)
        q = torch.where(q_valid, sampler_head_logps.exp(), 0.0)
        p_mass, q_mass = p.sum(-1), q.sum(-1)
        rho = (1 - q_mass).clamp_min(eps) / (1 - p_mass).clamp_min(eps)
        alpha = rho * weight_fn(1.0 / rho)
        log_ratio = torch.where(q_valid, train_head_logps - sampler_head_logps, 0.0)
        # Bounded like the sampled token's weight: a floor-only rule keeps exp overflow (inf), and q = 0 * inf is NaN.
        head_weights = weight_fn(log_ratio.clamp(min = -20.0, max = 20.0).exp())
        # q = 0 (outside the sampler's support) contributes nothing, even against an unbounded weight.
        residual = torch.where(q_valid, q * head_weights, 0.0) - alpha.unsqueeze(-1) * p
        residual = torch.where(head_mask, residual, 0.0)
    correction = (residual * torch.where(head_mask, train_head_logps, 0.0)).sum(-1)
    return correction, q_mass, p_mass


def _head_projection(lm_head, lm_head_bias):
    """The GRPO scorer's projection precision (chunked_hidden_states_selective_log_softmax): float32-output
    logits under UNSLOTH_VLLM_FP32_LM_HEAD=1, or by default for a 16-bit CUDA head; otherwise the head's own
    dtype under the caller's autocast. Returns (mode, lm_head, lm_head_bias)."""
    from unsloth_zoo.fused_losses import chunked_logprob as _chunked_logprob
    from unsloth_zoo.rocm_build import is_rocm_torch
    flag = os.environ.get("UNSLOTH_VLLM_FP32_LM_HEAD", "").strip().lower()
    # is_rocm_torch, not torch.version.hip: ROCm SDK wheels leave hip unset, and the fp32 default would then copy
    # the whole head to float32 on every call (fp32_out_linear_ok is off on ROCm).
    fp32_cuda_default = (
        flag == "" and not is_rocm_torch(torch) and torch.cuda.is_available()
        and os.environ.get("UNSLOTH_LOGPROB_FP32_LOGITS", "1") == "1"
        and hasattr(torch.ops.aten.mm, "dtype")
    )
    fp32 = flag in ("1", "true", "on", "yes") or (fp32_cuda_default and _chunked_logprob.fp32_lm_head_auto_ok(lm_head))
    if not fp32:
        return "plain", lm_head, lm_head_bias
    if _chunked_logprob.fp32_out_linear_ok(lm_head):
        return "fp32_out", lm_head, lm_head_bias
    return "fp32", lm_head.to(torch.float32), None if lm_head_bias is None else lm_head_bias.to(torch.float32)


def _head_chunk_logps(x, lm_head, lm_head_bias, ids, logit_scale_multiply, logit_scale_divide,
                      logit_softcapping, temperature, from_hidden, mode = "plain"):
    out_device = x.device
    if from_hidden:
        x = x.to(device = lm_head.device, dtype = lm_head.dtype)
        if mode == "fp32_out":
            from unsloth_zoo.fused_losses import chunked_logprob as _chunked_logprob
            with torch.autocast(device_type = x.device.type, enabled = False):
                logits = _chunked_logprob.fp32_out_linear(x, lm_head, lm_head_bias)
        elif mode == "fp32":
            # The scorer runs under bf16 / fp16 autocast, which would downcast this matmul.
            with torch.autocast(device_type = x.device.type, enabled = False):
                logits = torch.nn.functional.linear(x, lm_head, lm_head_bias)
        else:
            logits = torch.nn.functional.linear(x, lm_head, lm_head_bias)
        if logit_scale_multiply != 0.0:
            logits = logits * logit_scale_multiply
        if logit_scale_divide != 0.0:
            logits = logits / logit_scale_divide
        if logit_softcapping != 0.0:
            logits = logit_softcapping * torch.tanh(logits / logit_softcapping)
    else:
        logits = x
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
    if temperature != 1.0:
        logits = logits / temperature
    lse = torch.logsumexp(logits, dim = -1, keepdim = True)
    out = logits.gather(-1, ids.to(logits.device).clamp_min(0)) - lse
    return out.to(out_device)


def grpo_topk_head_logprobs(hidden_states, lm_head, head_ids, chunks = 4, logit_scale_multiply = 0.0,
                            logit_scale_divide = 0.0, logit_softcapping = 0.0, temperature = 1.0,
                            lm_head_bias = None):
    """Trainer log-probs at the sampler head ids, normalized over the full vocabulary.

    hidden_states: [R, T, H] hidden states (projected by lm_head with the same scale / softcap /
    temperature as the GRPO scorer) or [R, T, V] logits already scaled by the forward.
    head_ids: [R, T, k] (negative = missing slot, gathered as id 0 and masked by the caller).
    Each row chunk is checkpointed: forward keeps no [rows, V] logits, backward recomputes them.
    Returns [R, T, k] float32 with gradient to hidden_states (and lm_head when it trains).
    """
    R, T, k = head_ids.shape
    from_hidden = hidden_states.shape[-1] == lm_head.shape[1] if lm_head is not None else False
    flat_x = hidden_states.reshape(R * T, hidden_states.shape[-1])
    flat_ids = head_ids.reshape(R * T, k).to(torch.long)
    n_rows = flat_x.shape[0]
    if n_rows == 0:
        return hidden_states.new_zeros((R, T, k), dtype = torch.float32)
    # Skip headless positions (all slots < 0, masked by the caller); keep rows per chunk so the peak does not grow.
    # Hidden states only: gathering [rows, V] raw logits would copy the whole input outside the checkpoints.
    rows = None
    keep = (flat_ids >= 0).any(dim = -1) if from_hidden else None
    n_keep = int(keep.sum()) if from_hidden else n_rows
    if n_keep < n_rows:
        rows = keep.nonzero().squeeze(1)
        chunks = -(-int(chunks) * n_keep // n_rows)
        flat_x, flat_ids = flat_x.index_select(0, rows), flat_ids.index_select(0, rows)
        if n_keep == 0:
            return hidden_states.new_zeros((R, T, k), dtype = torch.float32) + 0 * flat_x.sum()
    n = flat_x.shape[0]
    chunks = max(1, min(int(chunks), n))
    bounds = [(i * n) // chunks for i in range(chunks + 1)]
    needs_grad = torch.is_grad_enabled() and (
        flat_x.requires_grad or (from_hidden and lm_head.requires_grad)
        or (lm_head_bias is not None and lm_head_bias.requires_grad)
    )
    mode = "plain"
    if from_hidden:
        mode, lm_head, lm_head_bias = _head_projection(lm_head, lm_head_bias)
    outs = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        args = (flat_x[a:b], lm_head, lm_head_bias, flat_ids[a:b], logit_scale_multiply, logit_scale_divide,
                logit_softcapping, temperature, from_hidden, mode)
        if needs_grad:
            from .gradient_checkpointing import _torch_checkpoint
            outs.append(_torch_checkpoint()(_head_chunk_logps, *args, use_reentrant = False))
        else:
            outs.append(_head_chunk_logps(*args))
    out = torch.cat(outs, dim = 0)
    if rows is not None:
        out = out.new_zeros((n_rows, k)).index_copy(0, rows, out)
    return out.reshape(R, T, k)


SCORE_CENTERING_FUSED_ENV = "UNSLOTH_GRPO_SCORE_CENTERING_FUSED"


def _fused_head_route_ok(lm_head):
    """The GRPO scorer's own fused-kernel conditions (chunked_hidden_states_selective_log_softmax): the fused linear
    kernel is on and, when the scorer would want float32 logits, it already scores this head with float32-out logits."""
    if os.environ.get(SCORE_CENTERING_FUSED_ENV, "1").strip().lower() in ("0", "false", "off", "no"):
        return False
    if os.environ.get("UNSLOTH_FUSED_LINEAR", "1") == "0" or os.environ.get("UNSLOTH_GRPO_CHUNKED_LOGPROBS", "1") == "0":
        return False
    from unsloth_zoo.fused_losses import chunked_logprob as _chunked_logprob
    from unsloth_zoo.rocm_build import is_rocm_torch
    if not _chunked_logprob._FUSED_LINEAR:
        return False
    flag = os.environ.get("UNSLOTH_VLLM_FP32_LM_HEAD", "").strip().lower()
    fp32_lm_head = flag in ("1", "true", "on", "yes") or (
        flag == "" and not is_rocm_torch(torch) and torch.cuda.is_available()
        and os.environ.get("UNSLOTH_LOGPROB_FP32_LOGITS", "1") == "1"
        and hasattr(torch.ops.aten.mm, "dtype") and _chunked_logprob.fp32_lm_head_auto_ok(lm_head)
    )
    return not fp32_lm_head or _chunked_logprob.fused_fp32_logits_ok(lm_head)


def grpo_fused_logps_and_head(hidden_states, lm_head, index, head_ids, logit_scale_multiply = 0.0,
                              logit_scale_divide = 0.0, logit_softcapping = 0.0, temperature = 1.0,
                              lm_head_bias = None):
    """Sampled-token log-probs [R, T] and the centering head's log-probs [R, T, k] from one vocabulary pass.

    The separate head pass (grpo_topk_head_logprobs) projects every row through lm_head again in forward and twice
    more in its checkpointed backward. Here fused_linear_logprobs(score_ids = head_ids) scores the sampled token and
    the k head ids together: one projection in forward, one recompute in backward. Missing slots (id < 0) come back
    as 0 (the caller masks them). Returns None when the scorer would not use the fused kernel for this head, or under
    UNSLOTH_GRPO_SCORE_CENTERING_FUSED=0; the caller then keeps the two-pass path.
    """
    if lm_head is None or hidden_states.shape[-1] != lm_head.shape[1] or not _fused_head_route_ok(lm_head):
        return None
    from unsloth_zoo.fused_losses.fused_linear import fused_linear_logprobs
    value = os.environ.get("UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK", "0").strip()
    max_rows = int(value) if value.isdigit() else 0
    logps, head = fused_linear_logprobs(
        hidden_states, lm_head, index,
        bias = lm_head_bias,
        temperature = temperature,
        logit_scale_multiply = logit_scale_multiply or 0.0,
        logit_scale_divide = logit_scale_divide or 0.0,
        logit_softcapping = logit_softcapping or 0.0,
        max_rows_per_chunk = max_rows if max_rows > 0 else None,
        score_ids = head_ids.to(device = index.device, dtype = torch.long),
    )
    return logps, head


class _TopKState:
    def __init__(self):
        self.rollouts = OrderedDict()
        self.rollout_id = 0
        self.consumed_since_record = True
        self.calls_in_rollout = 0
        # Set when the loss does not use centering: the generate wrapper then neither asks for k logprobs nor records.
        self.paused = False
        self.stats = dict(recorded = 0, rows_matched = 0, rows_unmatched = 0, tokens_short_head = 0, records_ambiguous = 0)
        self.warned_unmatched = False


_STATE = _TopKState()


def reset_score_centering():
    global _STATE
    _STATE = _TopKState()


def score_centering_stats():
    return dict(_STATE.stats)


def pause_score_centering_record():
    """The GRPO loss calls this when it does not center (refused, or another loss_type): drop the stored heads and
    stop recording until a centering lookup runs again. Returns True when it was recording."""
    was = not _STATE.paused
    _STATE.paused = True
    _STATE.rollouts.clear()
    _STATE.consumed_since_record = True
    _STATE.calls_in_rollout = 0
    return was


def _make_key(token_ids, pad_token_id):
    if pad_token_id is None:
        return tuple(token_ids)
    return tuple(t for t in token_ids if t != pad_token_id)


def _position_head(position, k):
    """(ids, logps) of the k best-ranked entries of one vLLM logprob position (dict token -> Logprob).
    vLLM puts the sampled token first with its true rank; it belongs to the head only if rank <= k."""
    entries = []
    for token_id, logprob in position.items():
        rank = getattr(logprob, "rank", None)
        if rank is not None and rank <= k:
            entries.append((rank, int(token_id), float(logprob.logprob)))
    entries.sort()
    return [e[1] for e in entries[:k]], [e[2] for e in entries[:k]]


def _is_flat_logprobs(positions):
    return all(hasattr(positions, name) for name in ("start_indices", "end_indices", "token_ids", "logprobs", "ranks"))


def _flatten_positions(positions, n):
    if n == 0:
        return [], [], [], []
    if _is_flat_logprobs(positions):
        starts, ends = positions.start_indices, positions.end_indices
        a, b = starts[0], ends[n - 1]
        lengths = [e - s for s, e in zip(starts[:n], ends[:n])]
        if min(lengths) < 0 or starts[1:n] != ends[:n - 1]:
            raise ValueError("non-contiguous FlatLogprobs")
        return positions.token_ids[a:b], positions.logprobs[a:b], positions.ranks[a:b], lengths
    selected = [positions[j] or {} for j in range(n)]
    values = list(itertools.chain.from_iterable(position.values() for position in selected))
    token_ids = list(itertools.chain.from_iterable(selected))
    # A missing rank raises here: record_rollout_topk falls back to the per-position path (getattr default None).
    return (token_ids, list(map(_GET_LOGPROB, values)), list(map(_GET_RANK, values)),
            [len(position) for position in selected])


def _completion_head(positions, n_tokens, k):
    """Vectorized _completion_head_reference: (ids [n_tokens, k], -1 = missing; logps; count of positions with < k entries)."""
    n = min(n_tokens, len(positions))
    ids = numpy.full((n_tokens, k), -1, dtype = numpy.int32)
    logps = numpy.full((n_tokens, k), -numpy.inf, dtype = numpy.float32)
    if n == 0:
        return torch.from_numpy(ids), torch.from_numpy(logps), 0
    token_ids, logprobs, ranks, lengths = _flatten_positions(positions, n)
    if None in ranks:
        # rank None never joins the head; k + 1 drops it the same way.
        ranks = [k + 1 if r is None else r for r in ranks]
    tok = numpy.array(token_ids, dtype = numpy.int64)
    if tok.size == 0:
        return torch.from_numpy(ids), torch.from_numpy(logps), n
    rank = numpy.array(ranks, dtype = numpy.int64)
    lp = numpy.array(logprobs, dtype = numpy.float64).astype(numpy.float32)
    pos = numpy.repeat(numpy.arange(n, dtype = numpy.int64), numpy.array(lengths, dtype = numpy.int64))
    if tok.shape != rank.shape or tok.shape != lp.shape or tok.shape != pos.shape:
        raise ValueError("ragged logprob fields")
    width = int(tok.max()) + 1
    if int(tok.min()) < 0 or width * n >= 1 << 62:
        raise ValueError("token ids out of range")
    # Last entry per (position, id), as a dict built in order keeps.
    key = pos * width + tok
    order = numpy.argsort(key, kind = "stable")
    key = key[order]
    last = numpy.ones(key.shape, dtype = bool)
    last[:-1] = key[1:] != key[:-1]
    keep = order[last]
    keep = keep[rank[keep] <= k]
    if keep.size == 0:
        return torch.from_numpy(ids), torch.from_numpy(logps), n
    tok, rank, lp, pos = tok[keep], rank[keep], lp[keep], pos[keep]
    # Ids are unique per position, so (position, rank, id) packs into one key with no ties.
    rank = rank - int(rank.min())
    span = int(rank.max()) + 1
    if width * span * n >= 1 << 62:
        raise ValueError("ranks out of range")
    order = numpy.argsort((pos * span + rank) * width + tok)
    tok, lp, pos = tok[order], lp[order], pos[order]
    counts = numpy.bincount(pos, minlength = n)
    slot = numpy.arange(pos.size, dtype = numpy.int64) - (numpy.cumsum(counts) - counts)[pos]
    head = slot < k
    pos, slot = pos[head], slot[head]
    ids[pos, slot] = tok[head]
    logps[pos, slot] = lp[head]
    short = int((counts < k).sum())
    return torch.from_numpy(ids), torch.from_numpy(logps), short


def _completion_head_reference(positions, n_tokens, k):
    n = min(n_tokens, len(positions))
    ids = torch.full((n_tokens, k), -1, dtype = torch.int32)
    logps = torch.full((n_tokens, k), -math.inf, dtype = torch.float32)
    short = 0
    for j in range(n):
        position = positions[j]
        if position is None:
            short += 1
            continue
        head_ids, head_logps = _position_head(position, k)
        m = len(head_ids)
        if m < k:
            short += 1
        if m:
            ids[j, :m] = torch.tensor(head_ids, dtype = torch.int32)
            logps[j, :m] = torch.tensor(head_logps, dtype = torch.float32)
    return ids, logps, short


def _hash_multimodal(h, value):
    if isinstance(value, dict):
        for key in sorted(value, key = str):
            h.update(repr(key).encode())
            _hash_multimodal(h, value[key])
    elif isinstance(value, (list, tuple)):
        h.update(f"[{len(value)}".encode())
        for item in value:
            _hash_multimodal(h, item)
    elif value is None or isinstance(value, (str, bytes, int, float, bool)):
        h.update(repr(value).encode())
    elif torch.is_tensor(value):
        t = value.detach().cpu().contiguous()
        h.update(repr((t.dtype, tuple(t.shape))).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    elif hasattr(value, "tobytes"):
        h.update(repr((type(value).__name__, getattr(value, "mode", None), getattr(value, "size", None),
                       getattr(value, "shape", None), str(getattr(value, "dtype", None)))).encode())
        h.update(value.tobytes())
    else:
        # Unknown types: keyed by identity, so distinct live objects never match.
        h.update(repr(("object", id(value))).encode())


def _multimodal_contexts(prompts, n):
    """One fingerprint per request (None = text-only); None if the prompts don't match n outputs."""
    if isinstance(prompts, dict):
        prompts = [prompts]
    if not isinstance(prompts, (list, tuple)) or len(prompts) != n:
        return None
    contexts = []
    for prompt in prompts:
        data = prompt.get("multi_modal_data", None) if isinstance(prompt, dict) else None
        if not data:
            contexts.append(None)
            continue
        try:
            h = hashlib.blake2b(digest_size = 16)
            _hash_multimodal(h, data)
            contexts.append(h.digest())
        except Exception:
            contexts.append(object())
    return contexts


def record_rollout_topk(request_outputs, k, contexts = None):
    """Store vLLM's top-k head per token; returns rows stored. Keys seen under two contexts are dropped."""
    store, store_contexts, ambiguous = {}, {}, set()
    for i, request_output in enumerate(request_outputs):
        prompt_ids = list(getattr(request_output, "prompt_token_ids", None) or [])
        context = contexts[i] if contexts is not None and i < len(contexts) else None
        if context is None and getattr(request_output, "multi_modal_placeholders", None):
            # Placeholders without inputs (older vLLM): fresh context, so repeated keys are ambiguous.
            context = object()
        for completion in getattr(request_output, "outputs", None) or []:
            positions = getattr(completion, "logprobs", None)
            token_ids = list(getattr(completion, "token_ids", None) or [])
            if positions is None or len(token_ids) == 0:
                continue
            n = min(len(token_ids), len(positions))
            try:
                ids, logps, short = _completion_head(positions, len(token_ids), k)
            except Exception:
                ids, logps, short = _completion_head_reference(positions, len(token_ids), k)
            _STATE.stats["tokens_short_head"] += short + (len(token_ids) - n)
            # Keyed by every token; lookups drop pad ids on both sides (a pad id can be a real EOS).
            key = tuple(prompt_ids + token_ids)
            if key in store and store_contexts[key] != context:
                ambiguous.add(key)
            store[key] = (ids, logps)
            store_contexts[key] = context
            _STATE.stats["recorded"] += 1
    stored = len(store)
    if store:
        # A training lookup closes the rollout; generate calls before the next one join it.
        if _STATE.consumed_since_record or not _STATE.rollouts or _STATE.calls_in_rollout >= _MAX_RECORD_CALLS:
            _STATE.rollout_id += 1
            _STATE.rollouts[_STATE.rollout_id] = {"raw": {}, "index": {}, "prompts": {}, "contexts": {}, "ambiguous": set()}
            _STATE.consumed_since_record = False
            _STATE.calls_in_rollout = 0
        _STATE.calls_in_rollout += 1
        rollout = next(reversed(_STATE.rollouts.values()))
        seen = rollout["contexts"]
        for key, context in store_contexts.items():
            if key in seen and seen[key] != context:
                ambiguous.add(key)
            seen[key] = context
        _STATE.stats["records_ambiguous"] += len(ambiguous - rollout["ambiguous"])
        rollout["ambiguous"] |= ambiguous
        rollout["raw"].update(store)
        for key in store:
            if key in rollout["ambiguous"]:
                del rollout["raw"][key]
                stored -= 1
        # Lookups fall back to older rollouts; drop ambiguous keys there too.
        for older in _STATE.rollouts.values():
            if older is not rollout and not ambiguous.isdisjoint(older["raw"]):
                for key in ambiguous:
                    older["raw"].pop(key, None)
                older["index"].clear()
                older["prompts"].clear()
        rollout["index"].clear()
        rollout["prompts"].clear()
        while len(_STATE.rollouts) > _MAX_ROLLOUTS:
            _STATE.rollouts.popitem(last = False)
    return stored


def _raise_logprobs(params, k):
    """Raise logprobs to k; returns each params' prior value (False = no logprobs field)."""
    items = params if isinstance(params, (list, tuple)) else [params]
    # Read all values before raising: a SamplingParams shared across rows would read back k and never be lowered.
    asked = [False if p is None or not hasattr(p, "logprobs") else getattr(p, "logprobs", None) for p in items]
    for p, current in zip(items, asked):
        if current is not False and (current is None or current < k):
            p.logprobs = k
    return asked


def _lower_logprobs(params, asked, k):
    items = params if isinstance(params, (list, tuple)) else [params]
    for p, before in zip(items, asked):
        if before is not False and (before is None or before < k) and getattr(p, "logprobs", None) == k:
            p.logprobs = before


def _request_flat_logprobs(params, asked, k):
    """Set flat_logprobs for requests wanting fewer than k logprobs, but never with prompt_logprobs (those would come back flat)."""
    items = params if isinstance(params, (list, tuple)) else [params]
    flipped = []
    for p, before in zip(items, asked):
        if before is False or (before is not None and before >= k):
            continue
        if getattr(p, "flat_logprobs", None) is not False or getattr(p, "prompt_logprobs", None) is not None:
            continue
        try:
            p.flat_logprobs = True
        except Exception:
            continue
        flipped.append(p)
    return flipped


def _cut_flat(positions, token_ids, asked):
    """_as_requested without building every Logprob: each id keeps its last entry, at the slot of its first."""
    import sys
    Logprob = getattr(sys.modules[type(positions).__module__], "Logprob")
    L = len(positions)
    n = min(L, len(token_ids))
    out = [{} for _ in range(n)]
    if n:
        starts, ends = positions.start_indices, positions.end_indices
        a, b = starts[0], ends[n - 1]
        lengths = [e - s for s, e in zip(starts[:n], ends[:n])]
        if min(lengths) < 0 or starts[1:n] != ends[:n - 1]:
            raise ValueError("non-contiguous FlatLogprobs")
        if b > a:
            # One slice per column: vLLM's numpy-backed columns convert per element on index reads.
            flat_ids, flat_logps, flat_ranks = positions.token_ids[a:b], positions.logprobs[a:b], positions.ranks[a:b]
            decoded = getattr(positions, "decoded_tokens", None)
            decoded = [None] * (b - a) if decoded is None else decoded[a:b]
            # A rank None entry is kept only as the sampled token.
            ranks = [asked + 1 if r is None else r for r in flat_ranks] if None in flat_ranks else flat_ranks
            tok = numpy.array(flat_ids, dtype = numpy.int64)
            rank = numpy.array(ranks, dtype = numpy.int64)
            pos = numpy.repeat(numpy.arange(n, dtype = numpy.int64), numpy.array(lengths, dtype = numpy.int64))
            sampled = numpy.array([int(t) for t in token_ids[:n]], dtype = numpy.int64)
            width = int(max(int(tok.max()), int(sampled.max()))) + 1
            if int(tok.min()) < 0 or int(sampled.min()) < 0 or width * n >= 1 << 62 or rank.shape != tok.shape:
                raise ValueError("token ids out of range")
            key = pos * width + tok
            order = numpy.argsort(key, kind = "stable")
            key = key[order]
            first_of = numpy.ones(key.shape, dtype = bool)
            first_of[1:] = key[1:] != key[:-1]
            last_of = numpy.ones(key.shape, dtype = bool)
            last_of[:-1] = key[1:] != key[:-1]
            first, last = order[first_of], order[last_of]
            keep = (tok[last] == sampled[pos[last]]) | (rank[last] <= asked)
            first, last = first[keep], last[keep]
            by_first = numpy.argsort(first)
            first, last = first[by_first], last[by_first]
            for j, f, e in zip(pos[first].tolist(), first.tolist(), last.tolist()):
                out[j][flat_ids[f]] = Logprob(logprob = flat_logps[e], rank = flat_ranks[e], decoded_token = decoded[e])
    for j in range(n, L):
        out.append(positions[j])
    return out


def _as_requested(completion, asked):
    """Keep only the sampled token plus ranks <= asked: TRL >= 1.x reads rank-sorted entry 0 as the sampled logprob."""
    positions = getattr(completion, "logprobs", None)
    if positions is None:
        return
    if asked is None:
        completion.logprobs = None
        return
    token_ids = list(getattr(completion, "token_ids", None) or [])
    if _is_flat_logprobs(positions):
        try:
            completion.logprobs = _cut_flat(positions, token_ids, asked)
            return
        except Exception:
            pass
    cut = []
    for j, position in enumerate(positions):
        if position is None or j >= len(token_ids):
            cut.append(position)
            continue
        sampled = int(token_ids[j])
        kept = {}
        for token_id, logprob in position.items():
            rank = getattr(logprob, "rank", None)
            if int(token_id) == sampled or (rank is not None and rank <= asked):
                kept[token_id] = logprob
        cut.append(kept)
    completion.logprobs = cut


def _restore_requested(outputs_list, asked, k):
    asked = [a for a in asked if a is not False]
    if not asked:
        return 0
    if len(asked) != 1 and len(asked) != len(outputs_list):
        return 0
    done = 0
    for i, request_output in enumerate(outputs_list):
        want = asked[0] if len(asked) == 1 else asked[i]
        if want is not None and want >= k:
            continue
        for completion in getattr(request_output, "outputs", None) or []:
            _as_requested(completion, want)
            done += 1
    return done


def _lift_engine_max_logprobs(llm, k):
    # Same lift as unsloth's async engine: max_logprobs is checked only at add_request.
    for path in (("llm_engine", "model_config"), ("llm_engine", "vllm_config", "model_config")):
        obj = llm
        for name in path:
            obj = getattr(obj, name, None)
            if obj is None:
                break
        if obj is not None and hasattr(obj, "max_logprobs"):
            limit = getattr(obj, "max_logprobs", None)
            if limit is not None and 0 <= limit < k:
                obj.max_logprobs = k


def wrap_vllm_generate_topk(llm, k):
    """Request the top-k head from every `llm.generate` call and record it. Idempotent."""
    generate = getattr(llm, "generate", None)
    if generate is None or getattr(generate, "_unsloth_score_centering", False):
        return llm
    _lift_engine_max_logprobs(llm, k)

    @functools.wraps(generate)
    def generate_with_topk_record(*args, **kwargs):
        if _STATE.paused:
            return generate(*args, **kwargs)
        asked, params = [], None
        if "sampling_params" in kwargs:
            params = kwargs["sampling_params"]
        elif len(args) > 1:
            params = args[1]
        flipped = []
        if params is not None:
            asked = _raise_logprobs(params, k)
            flipped = _request_flat_logprobs(params, asked, k)
        prompts = kwargs["prompts"] if "prompts" in kwargs else (args[0] if args else None)
        try:
            outputs = generate(*args, **kwargs)
        finally:
            if params is not None:
                _lower_logprobs(params, asked, k)
            for p in flipped:
                p.flat_logprobs = False
        outputs_list = outputs if isinstance(outputs, (list, tuple)) else [outputs]
        try:
            record_rollout_topk(outputs_list, k, _multimodal_contexts(prompts, len(outputs_list)))
        except Exception as error:
            warnings.warn(f"Unsloth: score centering could not record the sampler top-k head: {error}")
        try:
            _restore_requested(outputs_list, asked, k)
        except Exception as error:
            warnings.warn(
                "Unsloth: score centering could not cut vLLM's logprobs back to the sampled token, so TRL may "
                f"read the top-1 token's logprob as the sampled one: {error}"
            )
        if flipped:
            items = params if isinstance(params, (list, tuple)) else [params]
            flipped_ids = {id(p) for p in flipped}
            for i, request_output in enumerate(outputs_list):
                if len(items) == 1:
                    owner = items[0]
                elif len(items) == len(outputs_list):
                    owner = items[i]
                else:
                    break
                if id(owner) not in flipped_ids:
                    continue
                for completion in getattr(request_output, "outputs", None) or []:
                    if _is_flat_logprobs(getattr(completion, "logprobs", None)):
                        completion.logprobs = list(completion.logprobs)
        return outputs

    generate_with_topk_record._unsloth_score_centering = True
    llm.generate = generate_with_topk_record
    return llm


def _lookup(key, pad_token_id):
    for rollout in reversed(_STATE.rollouts.values()):
        raw = rollout["raw"]
        if pad_token_id is None:
            found = raw.get(key, None)
        else:
            index = rollout["index"].get(pad_token_id, None)
            if index is None:
                index = {_make_key(full, pad_token_id): full for full in raw}
                rollout["index"][pad_token_id] = index
            full = index.get(key, None)
            found = None if full is None else raw[full]
        if found is not None:
            return found
    return None


_HASH_MOD = (1 << 61) - 1
_HASH_BASE = 1000003


def _hash_tokens(tokens):
    h = 0
    for t in tokens:
        h = (h * _HASH_BASE + int(t) + 1) % _HASH_MOD
    return h


def _prompt_index(rollout, pad_token_id):
    """{(len, hash) of the pad-stripped prompt: [(stripped prompt, full key)]} plus the sorted prompt lengths, built
    once per pad id."""
    index = rollout["prompts"].get(pad_token_id, None)
    if index is None:
        by_prompt = {}
        for full, (head_ids, _) in rollout["raw"].items():
            prompt = _make_key(full[:len(full) - head_ids.shape[0]], pad_token_id)
            by_prompt.setdefault((len(prompt), _hash_tokens(prompt)), []).append((prompt, full))
        index = (by_prompt, sorted({m for m, _ in by_prompt}))
        rollout["prompts"][pad_token_id] = index
    return index


def _segment_start(row, kept, m, full, n_gen, pad_token_id, prompt_width):
    """Row column where a record's generated tokens start (its prompt being the row's first m kept tokens), or None
    when the row does not hold that generation there."""
    if m == 0:
        # A prompt of pad ids only (BOS == EOS == pad): no kept token to anchor on, so use the row's prompt boundary.
        return prompt_width
    prompt = full[:len(full) - n_gen]
    trailing = 0
    if pad_token_id is not None:
        while trailing < len(prompt) and prompt[len(prompt) - 1 - trailing] == pad_token_id:
            trailing += 1
    start = kept[m - 1] + 1 + trailing
    if pad_token_id is not None and any(t != pad_token_id for t in row[kept[m - 1] + 1:start]):
        return None
    return start


def lookup_rollout_topk(input_ids, logits_to_keep, k, pad_token_id = None):
    """Sampler heads for a TRL batch laid out as [left-padded prompt | right-padded completion].

    Returns (ids [B, logits_to_keep, k] long, -1 = missing; logps [B, logits_to_keep, k] float32;
    matched [B] bool), column j holding completion token j's head, on input_ids' device.

    Every recorded generate call whose prompt is a prefix of the row (pad ids dropped) and whose generated
    tokens follow it in the completion is placed at those columns, so each turn of a multi-turn row gets
    its own head. A row cut short (max_completion_length) keeps the heads of the tokens it still has.
    """
    B = input_ids.shape[0]
    ids = torch.full((B, logits_to_keep, k), -1, dtype = torch.int32)
    logps = torch.full((B, logits_to_keep, k), -math.inf, dtype = torch.float32)
    matched = torch.zeros(B, dtype = torch.bool)
    rows = input_ids.detach().cpu().tolist()
    indexes = [(rollout, _prompt_index(rollout, pad_token_id)) for rollout in reversed(_STATE.rollouts.values())]
    longest = max((lengths[-1] for _, (_, lengths) in indexes if lengths), default = 0)
    for b, row in enumerate(rows):
        width = len(row)
        prompt_width = width - logits_to_keep
        kept = [i for i, t in enumerate(row) if pad_token_id is None or t != pad_token_id]
        stripped = [row[i] for i in kept]
        p0 = sum(1 for i in kept if i < prompt_width)
        segments = []
        prefix_hash = None
        for rank, (rollout, (by_prompt, lengths)) in enumerate(indexes):
            # m == len(stripped): a generation of pad-id tokens only (pad == eos, an EOS-only completion).
            if not lengths or lengths[0] > len(stripped) or lengths[-1] < p0:
                continue
            if prefix_hash is None:
                # Prefix hashes only as far as the longest recorded prompt.
                prefix_hash, h = [0], 0
                for t in stripped[:longest]:
                    h = (h * _HASH_BASE + int(t) + 1) % _HASH_MOD
                    prefix_hash.append(h)
            for m in lengths:
                if m < p0:
                    continue
                if m > len(stripped):
                    break
                candidates = by_prompt.get((m, prefix_hash[m]), None)
                if not candidates:
                    continue
                row_prompt = tuple(stripped[:m])
                for prompt, full in candidates:
                    if prompt != row_prompt:
                        continue
                    head_ids, head_logps = rollout["raw"][full]
                    n_gen = head_ids.shape[0]
                    start = _segment_start(row, kept, m, full, n_gen, pad_token_id, prompt_width)
                    if start is None or start < prompt_width or start >= width:
                        continue
                    generated = full[len(full) - n_gen:]
                    n = min(n_gen, width - start)
                    j = n
                    if tuple(row[start:start + n]) != generated[:n]:
                        j = 0
                        while j < n and row[start + j] == generated[j]:
                            j += 1
                    # A shorter match is a row cut after j tokens: only padding may follow.
                    if j == 0 or (j < n and any(t != pad_token_id for t in row[start + j:])):
                        continue
                    # Whole matches first (a prefix match may be a sibling that shares the first tokens), then the
                    # newest rollout, then the longest.
                    segments.append((j < n, rank, -j, start - prompt_width, len(segments), head_ids, head_logps))
        filled = [False] * logits_to_keep
        for _, _, neg_j, c, _, head_ids, head_logps in sorted(segments, key = lambda x: x[:5]):
            kk = min(head_ids.shape[1], k)
            # Every column of a segment was checked against the row, so a partly covered one fills the rest.
            i, j = 0, -neg_j
            while i < j:
                if filled[c + i]:
                    i += 1
                    continue
                e = i
                while e < j and not filled[c + e]:
                    e += 1
                ids[b, c + i:c + e, :kk] = head_ids[i:e, :kk]
                logps[b, c + i:c + e, :kk] = head_logps[i:e, :kk]
                filled[c + i:c + e] = [True] * (e - i)
                matched[b] = True
                i = e
    n_matched = int(matched.sum())
    _STATE.stats["rows_matched"] += n_matched
    _STATE.stats["rows_unmatched"] += B - n_matched
    _STATE.consumed_since_record = True
    _STATE.paused = False
    if n_matched < B and not _STATE.warned_unmatched:
        _STATE.warned_unmatched = True
        warnings.warn(
            f"Unsloth: score centering found no sampler top-k head for {B - n_matched} of {B} rows; "
            "those rows train with plain IS REINFORCE. Score centering needs the colocated vLLM engine "
            "(fast_inference = True) generating through llm.generate."
        )
    device = input_ids.device
    return ids.to(device = device, dtype = torch.long), logps.to(device), matched.to(device)


def align_topk_with_mask(tensor, attention_mask, pad_value):
    """align_logprobs_with_mask for a [B, T, k] tensor: row b starts at its first nonzero mask column."""
    device = tensor.device
    T_src = tensor.shape[1]
    B, T = attention_mask.shape
    if T_src == 0:
        return torch.full((B, T, tensor.shape[2]), pad_value, dtype = tensor.dtype, device = device)
    left = torch.argmax(attention_mask.to(torch.int32), dim = 1).to(device)
    src = torch.arange(T, device = device).unsqueeze(0) - left.unsqueeze(1)
    valid = (src >= 0) & (src < T_src)
    index = src.clamp(0, T_src - 1).unsqueeze(-1).expand(B, T, tensor.shape[2])
    aligned = tensor.gather(1, index)
    return aligned.masked_fill(~valid.unsqueeze(-1), pad_value)
