# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Cross entropy over a packed LM head (GGUF output.weight), decoded in row chunks via its unsloth_* methods."""

__all__ = [
    "PACKED_LM_HEAD_CE",
    "packed_lm_head",
    "lm_head_weight_meta",
    "packed_head_ce_loss",
    "PackedHeadWeight",
    "packed_head_logprobs",
    "trainable_tokens_weight_meta",
]

import os

import torch
from torch.utils._pytree import tree_map

from unsloth_zoo.fused_losses import chunked_logprob as _chunked_logprob
from unsloth_zoo.fused_losses.stable_softmax import _softplus, target_grad

PACKED_LM_HEAD_CE = 1
_VOCAB_CHUNK = int(os.environ.get("UNSLOTH_PACKED_HEAD_VOCAB_CHUNK", "0") or 0)
# Allowance for the fp32 gradient accumulator before rows tile; 0 = 1/8 of the chunked logprob budget.
_ROW_TILE_BYTES = int(float(os.environ.get("UNSLOTH_PACKED_HEAD_ROW_TILE_MB", "0") or 0) * 1024 * 1024)
_PACKED_HEAD_CE_CALLS = 0
# Prescale so p ~ 1e-9 gradient terms do not underflow in fp16; a power of two divides back exactly.
_FP16_PRESCALE = 2.0 ** 14
_SUPPORTED_KWARGS = frozenset(("ignore_index", "logit_scale_multiply", "logit_scale_divide", "logit_softcapping",
                               "n_chunks", "label_smoothing", "logits_bias"))


def packed_lm_head(lm_head):
    if lm_head is None or not getattr(lm_head, "_unsloth_packed_lm_head", False):
        return None
    if not callable(getattr(lm_head, "unsloth_decode_rows", None)):
        return None
    return lm_head


def trainable_tokens_weight_meta(lm_head):
    if type(lm_head).__name__ != "TrainableTokensWrapper":
        return None
    adapter = lm_head._modules.get("token_adapter")
    deltas = getattr(adapter, "trainable_tokens_delta", None)
    base = getattr(adapter, "base_layer", None)
    weight = getattr(base, "weight", None)
    if not isinstance(weight, torch.Tensor) or not callable(getattr(deltas, "keys", None)):
        return None
    if getattr(lm_head, "disable_adapters", False) or not lm_head.active_adapters:
        return None
    active = [name for name in adapter.active_adapters if name in deltas]
    if not active:
        return None
    requires_grad = torch.is_grad_enabled() and weight.is_floating_point() and (
        weight.requires_grad or any(deltas[name].requires_grad for name in active)
    )
    return weight.detach().requires_grad_(requires_grad)


def lm_head_weight_meta(lm_head):
    """lm_head.weight for dtype / device / requires_grad reads, answered without decoding or merging the head."""
    head = packed_lm_head(lm_head)
    if head is None:
        meta = trainable_tokens_weight_meta(lm_head)
        return lm_head.weight if meta is None else meta
    return head.unsloth_weight_meta()


def packed_head_supports(kwargs):
    if any(key not in _SUPPORTED_KWARGS for key in kwargs):
        return False
    if float(kwargs.get("label_smoothing", 0.0) or 0.0) != 0.0:
        return False
    return kwargs.get("logits_bias", None) is None


def _vocab_chunk(n_rows, vocab_size, hidden_size, dtype, device):
    if _VOCAB_CHUNK > 0:
        return max(1, min(_VOCAB_CHUNK, vocab_size))
    budget = _chunked_logprob._default_chunk_gb(device) * (1024 ** 3) / 4
    size = torch.empty((), dtype = dtype).element_size()
    per_column = (4 + size) * max(int(n_rows), 1) + (size + 4) * hidden_size
    chunk = int(budget // per_column)
    if chunk >= 256:
        chunk = chunk // 256 * 256
    return max(1, min(chunk, vocab_size))


def _row_tile(n_rows, hidden_size, dtype, device):
    """Rows per tile of the gradient pass; n_rows (one pass, no extra head decodes) when the accumulator fits."""
    n_rows = max(int(n_rows), 1)
    if dtype == torch.float32:
        # The saved gradient is already as large as the accumulator: tiling would only add decodes.
        return n_rows
    budget = _ROW_TILE_BYTES
    if budget <= 0:
        budget = int(_chunked_logprob._default_chunk_gb(device) * (1024 ** 3) / 8)
    need = n_rows * hidden_size * 4
    if need <= budget:
        return n_rows
    # Tiles hold a quarter of the allowance: the saved 16-bit gradient already takes half the accumulator.
    tiles = -(-need // max(budget // 4, 1))
    return max(1, -(-n_rows // tiles))


def _chunk_softmax(z, local, m, s, t, multiply: float, divide: float, softcap: float, need_grad: bool, out_dtype):
    if multiply:
        z = z * multiply
    if divide:
        z = z / divide
    if softcap:
        z = torch.tanh(z / softcap) * softcap
    width = z.shape[1]
    inside = (local >= 0) & (local < width)
    at = local.clamp(0, width - 1).unsqueeze(1)
    picked = z.gather(1, at).squeeze(1)
    t = torch.where(inside, picked, t)
    # Eager only: reuse the fp32 score buffer. Keep capped z for its derivative.
    reuse = z.dtype == torch.float32 and not torch.is_grad_enabled() and not torch.compiler.is_compiling()
    # Stream just the non-target mass. Including a confident target rounds
    # away both the loss and its contribution to the hidden gradient.
    other = torch.where(inside, -torch.inf, picked).unsqueeze(1)
    scores = z.scatter_(1, at, other) if reuse and not softcap else z.scatter(1, at, other)
    new_m = torch.maximum(m, scores.amax(1))
    alpha = torch.exp(m - new_m)
    if reuse:
        e = scores.sub_(new_m.unsqueeze(1)).exp_()
    else:
        e = torch.exp(scores - new_m.unsqueeze(1))
    del scores
    s = s * alpha + e.sum(1)
    if not need_grad:
        return None, new_m, s, t, alpha
    if softcap:
        e = e * (1.0 - (z / softcap) ** 2)
    if out_dtype == torch.float16:
        e = e.mul_(_FP16_PRESCALE) if reuse else e * _FP16_PRESCALE
    return e.to(out_dtype), new_m, s, t, alpha


def _packed_head_pass(head, hidden, targets, dtype, chunk, multiply, divide, softcap, need_grad):
    # Autocast would recast the fp32-accumulating GEMM fallbacks to fp16 (logits past 65504 become inf).
    with torch.autocast(device_type = hidden.device.type, enabled = False):
        return _packed_head_pass_impl(head, hidden, targets, dtype, chunk, multiply, divide, softcap, need_grad)


def _packed_head_pass_impl(head, hidden, targets, dtype, chunk, multiply, divide, softcap, need_grad):
    from unsloth_zoo.fused_losses.fused_linear import _addmm_fp32, _mm_fp32

    n, H = hidden.shape
    V = int(head.out_features)
    device = hidden.device
    # Finite even when the first chunk contains just the target.
    m = torch.full((n,), torch.finfo(torch.float32).min, dtype = torch.float32, device = device)
    s = torch.zeros((n,), dtype = torch.float32, device = device)
    t = torch.zeros((n,), dtype = torch.float32, device = device)
    acc = torch.zeros((n, H), dtype = torch.float32, device = device) if need_grad else None
    for start in range(0, V, chunk):
        stop = min(V, start + chunk)
        weight = head.unsloth_decode_rows(start, stop, dtype)
        z = _mm_fp32(hidden, weight.t())
        e, m, s, t, alpha = _chunked_logprob._run(
            "packed_head_chunk", _chunk_softmax, z, targets - start, m, s, t, multiply, divide, softcap, need_grad, dtype,
        )
        del z
        if need_grad:
            acc.mul_(alpha.unsqueeze(1))
            _addmm_fp32(acc, e, weight)
        del e, weight
    nll = _softplus((m - t) + torch.log(s))
    grad = None
    if need_grad:
        if dtype == torch.float16:
            acc.div_(_FP16_PRESCALE)
        # A single-token vocabulary has no other mass. Otherwise s >= 1.
        others = target_grad(-nll)
        target_scale = others if not softcap else others * (1.0 - (t / softcap) ** 2)
        grad = acc.mul_((others / s.clamp_min(1.0)).unsqueeze(1))
        # Target rows in groups: full [n, H] fp32 copies would outgrow the vocab loop's own scratch.
        size = torch.empty((), dtype = dtype).element_size()
        budget = chunk * ((4 + size) * n + (size + 4) * H)
        group = max(1, min(n, budget // ((size + 8) * H)))
        for begin in range(0, n, group):
            end = min(n, begin + group)
            rows = head.unsloth_gather_rows(targets[begin:end], dtype).float()
            grad[begin:end].sub_(rows * target_scale[begin:end].unsqueeze(1))
            del rows
        scale = (multiply or 1.0) / (divide or 1.0)
        if scale != 1.0:
            grad.mul_(scale)
    return nll, grad


def _scale_grad(grad, factor, dtype):
    # Multiply in float32: float16 overflows past 65504, and a bfloat16 factor biases every element.
    factor = factor.to(grad.device)
    if torch.float16 in (grad.dtype, dtype) or grad.dtype == torch.bfloat16:
        if grad.dtype == torch.float32 or grad.dim() == 0:
            return (grad.float() * factor).to(dtype)
        # A 1-element (not 0-dim) factor joins type promotion: float32 math written as `dtype`, no float32 copies.
        return torch.mul(grad, factor.reshape([1] * grad.dim()), out = torch.empty_like(grad, dtype = dtype))
    return (grad * factor.to(grad.dtype)).to(dtype)


class _PackedHeadCE(torch.autograd.Function):
    """Hidden gradient is built in forward at GradScaler's `scale` to avoid underflow; backward divides it out."""

    @staticmethod
    def forward(ctx, hidden, head, targets, divisor, scale, dtype, chunk, multiply, divide, softcap):
        n, H = hidden.shape
        tile = _row_tile(n, H, dtype, hidden.device)
        if tile >= n:
            nll, grad = _packed_head_pass(head, hidden, targets, dtype, chunk, multiply, divide, softcap, True)
            loss = nll.sum() / divisor
            grad = grad.mul_(scale / divisor).to(hidden.dtype)
        else:
            # Row tiles bound the fp32 accumulator; each tile's scaled gradient lands in one half precision tensor.
            grad = torch.empty_like(hidden)
            factor = scale / divisor
            nll = []
            for begin in range(0, n, tile):
                end = min(n, begin + tile)
                sub_chunk = _vocab_chunk(end - begin, int(head.out_features), H, dtype, hidden.device)
                part_nll, part = _packed_head_pass(head, hidden[begin:end], targets[begin:end], dtype,
                                                   sub_chunk, multiply, divide, softcap, True)
                grad[begin:end].copy_(part.mul_(factor))
                del part
                nll.append(part_nll)
            loss = torch.cat(nll).sum() / divisor
        ctx.save_for_backward(grad, scale)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        grad, scale = ctx.saved_tensors
        factor = grad_output.detach().float().reshape(()) / scale
        return _scale_grad(grad, factor, grad.dtype), None, None, None, None, None, None, None, None, None


@torch.compiler.disable
def packed_head_ce_loss(head, hidden_states, labels, mask = None, n_items = None, shift_labels = True,
                        scaling = None, kwargs = None):
    global _PACKED_HEAD_CE_CALLS
    _PACKED_HEAD_CE_CALLS += 1
    kwargs = kwargs or {}
    ignore_index = int(kwargs.get("ignore_index", -100))
    meta = head.unsloth_weight_meta()
    dtype = meta.dtype
    hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    device = hidden.device if meta.device.type == "meta" else meta.device
    targets = _chunked_logprob._ce_targets(labels.to(torch.long), mask, shift_labels, ignore_index, device)
    divisor = _chunked_logprob._ce_divisor(n_items, targets, ignore_index, device)
    V = int(head.out_features)
    bad = (targets != ignore_index) & ((targets < 0) | (targets >= V))
    if targets.is_cuda:
        torch._assert_async(torch.logical_not(bad.any()))
    elif bool(bad.any()):
        raise IndexError(f"Unsloth: cross entropy target {int(targets[bad][0])} is out of bounds for a vocabulary "
                         f"of {V} (ignore_index = {ignore_index}).")
    keep = (targets != ignore_index).nonzero().reshape(-1)
    # Select before moving, so only supervised rows (and their gradient) cross devices.
    if keep.numel() == hidden.shape[0] == targets.numel():
        rows = hidden
    elif shift_labels and hidden.shape[0] == targets.numel() == keep.numel() + 1:
        # The shift always pads the final target, so it is the only unlabelled row.
        rows = hidden[:-1]
    else:
        rows = hidden.index_select(0, keep.to(hidden.device))
    rows = rows.to(device = device, dtype = dtype)
    targets = targets.index_select(0, keep)
    multiply = float(kwargs.get("logit_scale_multiply", 0.0) or 0.0)
    divide = float(kwargs.get("logit_scale_divide", 0.0) or 0.0)
    softcap = float(kwargs.get("logit_softcapping", 0.0) or 0.0)
    chunk = _vocab_chunk(rows.shape[0], V, rows.shape[1], dtype, rows.device)
    if rows.shape[0] == 0:
        # Zero loss still reaches hidden_states; one element so an fp16 sum cannot overflow (inf * 0 = NaN).
        return hidden_states.reshape(-1)[:1].float().sum() * 0.0
    if not torch.is_grad_enabled() or not rows.requires_grad:
        with torch.no_grad():
            nll, _ = _packed_head_pass(head, rows.detach(), targets, dtype, chunk, multiply, divide, softcap, False)
        return nll.sum() / divisor
    scale = scaling
    if hasattr(scale, "get_scale"):
        scale = scale.get_scale() if scale.is_enabled() else None
    scale = torch.as_tensor(1.0 if scale is None else scale, dtype = torch.float32, device = rows.device)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale).reshape(())
    return _PackedHeadCE.apply(rows, head, targets, divisor, scale, dtype, chunk, multiply, divide, softcap)


_LOGPROBS = os.environ.get("UNSLOTH_PACKED_HEAD_LOGPROBS", "1").strip().lower() not in ("0", "false", "off", "no")
PACKED_HEAD_LOGPROB_STATS = {"packed": 0, "dense": 0}


class PackedHeadWeight(torch.Tensor):
    """A packed head's weight, decoded once when an operator first needs its values, and freed with this tensor."""

    @staticmethod
    def __new__(cls, head):
        meta = head.unsloth_weight_meta()
        return torch.Tensor._make_wrapper_subclass(
            cls, (int(head.out_features), int(head.in_features)), dtype = meta.dtype, device = meta.device,
            requires_grad = False,
        )

    def __init__(self, head):
        self.head, self._dense = head, None

    def dense(self):
        if self._dense is None:
            PACKED_HEAD_LOGPROB_STATS["dense"] += 1
            with torch.no_grad():
                self._dense = self.head.unsloth_decode_rows(0, int(self.head.out_features), self.dtype)
        return self._dense

    def __repr__(self, *args, **kwargs):
        return f"PackedHeadWeight({tuple(self.shape)}, {self.dtype}, {self.device})"

    @classmethod
    def __torch_dispatch__(cls, func, types, args = (), kwargs = None):
        if func in (torch.ops.aten.detach.default, torch.ops.aten.alias.default):
            return args[0]
        plain = lambda x: x.dense() if isinstance(x, PackedHeadWeight) else x  # noqa: E731
        return func(*tree_map(plain, args), **tree_map(plain, kwargs or {}))


def _chunk_logprob(z, local, m, s, q, t, d, multiply: float, divide: float, softcap: float, temperature: float,
                   need_grad: bool, need_entropy: bool, out_dtype):
    if multiply:
        z = z * multiply
    if divide:
        z = z / divide
    slope = None
    if softcap:
        z = torch.tanh(z / softcap)
        slope = 1.0 - z * z
        z = z * softcap
    if temperature != 1.0:
        z = z / temperature
    width = z.shape[1]
    inside = (local >= 0) & (local < width)
    at = local.clamp(0, width - 1).unsqueeze(1)
    picked = z.gather(1, at).squeeze(1)
    t = torch.where(inside, picked, t)
    if slope is not None:
        d = torch.where(inside, slope.gather(1, at).squeeze(1), d)
    # Target stays out of the sums: near probability 1 the other tokens' mass would be lost to rounding.
    z = z.scatter(1, at, torch.where(inside, torch.finfo(z.dtype).min, picked).unsqueeze(1))
    new_m = torch.maximum(m, z.amax(1))
    alpha = torch.exp(m - new_m)
    z = z - new_m.unsqueeze(1)
    e = torch.exp(z)
    if need_entropy:
        q = alpha * (q + s * (m - new_m)) + (e * z.clamp(min = -200.0)).sum(1)
    s = s * alpha + e.sum(1)
    if not need_grad:
        return None, new_m, s, q, t, d, alpha
    if slope is not None:
        e = e * slope
    if out_dtype == torch.float16:
        e = e * _FP16_PRESCALE
    return e.to(out_dtype), new_m, s, q, t, d, alpha


def _logprob_pass(head, hidden, targets, dtype, chunk, multiply, divide, softcap, temperature, need_grad, need_entropy):
    from unsloth_zoo.fused_losses.fused_linear import _addmm_fp32, _mm_fp32

    n, H = hidden.shape
    V = int(head.out_features)
    f32 = dict(dtype = torch.float32, device = hidden.device)
    m = torch.full((n,), torch.finfo(torch.float32).min, **f32)
    s, q, t, d = torch.zeros(n, **f32), torch.zeros(n, **f32), torch.zeros(n, **f32), torch.ones(n, **f32)
    acc = torch.zeros((n, H), **f32) if need_grad else None
    for start in range(0, V, chunk):
        stop = min(V, start + chunk)
        weight = head.unsloth_decode_rows(start, stop, dtype)
        z = _mm_fp32(hidden, weight.t())
        e, m, s, q, t, d, alpha = _chunked_logprob._run(
            "packed_head_logprob", _chunk_logprob, z, targets - start, m, s, q, t, d,
            multiply, divide, softcap, temperature, need_grad, need_entropy, dtype,
        )
        del z
        if need_grad:
            acc.mul_(alpha.unsqueeze(1))
            _addmm_fp32(acc, e, weight)
        del e, weight
    gap = m + torch.log(s) - t
    # A target outside the vocabulary (an image placeholder in a prompt) scores 0 without gradient, as in the fused op.
    known = ((targets >= 0) & (targets < V)).float()
    logps = -torch.nn.functional.softplus(gap) * known
    others = torch.sigmoid(gap) * known
    entropy = None
    if need_entropy:
        entropy = others * (torch.log(s) - q / s + torch.nn.functional.softplus(-gap)) - torch.exp(logps) * logps
    if not need_grad:
        return logps, entropy, None
    scale = (multiply or 1.0) / (divide or 1.0) / temperature
    acc.mul_((-others * scale / (s * (_FP16_PRESCALE if dtype == torch.float16 else 1.0))).unsqueeze(1))
    factor = others * d * scale
    size = torch.empty((), dtype = dtype).element_size()
    budget = chunk * ((4 + size) * n + (size + 4) * H)
    group = max(1, min(n, budget // ((size + 8) * H)))
    for begin in range(0, n, group):
        end = min(n, begin + group)
        rows = head.unsloth_gather_rows(targets[begin:end].clamp(0, V - 1), dtype).float()
        acc[begin:end].add_(rows.mul_(factor[begin:end].unsqueeze(1)))
        del rows
    return logps, entropy, acc


class _PackedHeadLogprobs(torch.autograd.Function):
    """The gradient of each row needs only that row, so the pass that scores a row also builds it."""

    @staticmethod
    def forward(ctx, hidden, head, targets, dtype, args, need_entropy):
        n, H = hidden.shape
        V = int(head.out_features)
        # float16 runs as one tile: a half-precision gradient buffer would flush small values to zero.
        tile = n if dtype == torch.float16 else _row_tile(n, H, dtype, hidden.device)
        grad = None if tile >= n else torch.empty((n, H), dtype = dtype, device = hidden.device)
        logps, entropy = [], []
        for begin in range(0, n, tile):
            end = min(n, begin + tile)
            chunk = _vocab_chunk(end - begin, V, H, dtype, hidden.device)
            lp, ent, part = _logprob_pass(head, hidden[begin:end].to(dtype), targets[begin:end], dtype, chunk, *args, True,
                                          need_entropy)
            if grad is None:
                grad = part
            else:
                grad[begin:end].copy_(part)
            del part
            logps.append(lp)
            entropy.append(ent)
        logps = torch.cat(logps)
        entropy = torch.cat(entropy) if need_entropy else logps.new_empty(0)
        ctx.save_for_backward(grad)
        ctx.dtype = hidden.dtype
        ctx.mark_non_differentiable(entropy)
        return logps, entropy

    @staticmethod
    def backward(ctx, grad_logps, _):
        (grad,) = ctx.saved_tensors
        out = torch.mul(grad, grad_logps.float().unsqueeze(1), out = torch.empty_like(grad, dtype = ctx.dtype))
        return out, None, None, None, None, None


@torch.compiler.disable
def packed_head_logprobs(weight, hidden, targets, dtype, temperature = 1.0, logit_scale_multiply = 0.0,
                         logit_scale_divide = 0.0, logit_softcapping = 0.0, return_entropy = False):
    """Per-row float32 log probabilities of `targets` and their entropies (no gradient) over a PackedHeadWeight."""
    PACKED_HEAD_LOGPROB_STATS["packed"] += 1
    head = weight.head
    args = (float(logit_scale_multiply or 0.0), float(logit_scale_divide or 0.0), float(logit_softcapping or 0.0),
            float(temperature))
    # Autocast would recast the fp32-accumulating GEMM fallbacks to fp16.
    with torch.autocast(device_type = hidden.device.type, enabled = False):
        if hidden.shape[0] == 0:
            logps = hidden.float().sum(1)
            entropy = logps.detach()
        elif torch.is_grad_enabled() and hidden.requires_grad:
            logps, entropy = _PackedHeadLogprobs.apply(hidden, head, targets, dtype, args, return_entropy)
        else:
            with torch.no_grad():
                chunk = _vocab_chunk(hidden.shape[0], int(head.out_features), hidden.shape[1], dtype, hidden.device)
                logps, entropy, _ = _logprob_pass(head, hidden.to(dtype), targets, dtype, chunk, *args, False, return_entropy)
    return (logps, entropy) if return_entropy else logps
