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

"""Cross entropy over an LM head whose weight stays packed (Unsloth's GGUF output.weight).

A packed head never holds its 16-bit [V, H] weight: it decodes a range of vocabulary rows on request. The loss runs
over vocabulary chunks with an online log-sum-exp, decoding each chunk once per step, and builds the hidden-state
gradient in the same pass (rescaled as the running max moves), so backward only scales it. The head protocol:

* `_unsloth_packed_lm_head = True`, `in_features`, `out_features`
* `unsloth_decode_rows(start, stop, dtype)`: rows [start, stop) of the head weight, `(stop - start, H)`
* `unsloth_gather_rows(index, dtype)`: the rows at `index` (LongTensor), `(len(index), H)`
* `unsloth_weight_meta()`: an empty tensor with the head's compute dtype and device (metadata reads, no decode)
"""

__all__ = [
    "PACKED_LM_HEAD_CE",
    "packed_lm_head",
    "lm_head_weight_meta",
    "packed_head_ce_loss",
]

import os

import torch

from unsloth_zoo.fused_losses import chunked_logprob as _chunked_logprob

# Protocol version Unsloth checks before keeping a GGUF head packed.
PACKED_LM_HEAD_CE = 1
# Vocabulary rows per chunk; 0 sizes it from the chunk budget (UNSLOTH_LOGPROB_CHUNK_GB, at most half the free memory).
_VOCAB_CHUNK = int(os.environ.get("UNSLOTH_PACKED_HEAD_VOCAB_CHUNK", "0") or 0)
_PACKED_HEAD_CE_CALLS = 0  # engagement count (tests)
# Kwargs the vocabulary-chunked loss implements; anything else (label smoothing, a logits bias) scores the head's
# own forward over all rows.
_SUPPORTED_KWARGS = frozenset(("ignore_index", "logit_scale_multiply", "logit_scale_divide", "logit_softcapping",
                               "n_chunks", "label_smoothing", "logits_bias"))


def packed_lm_head(lm_head):
    """The head when it is a packed LM head (see the module docstring), else None."""
    if lm_head is None or not getattr(lm_head, "_unsloth_packed_lm_head", False):
        return None
    if not callable(getattr(lm_head, "unsloth_decode_rows", None)):
        return None
    return lm_head


def lm_head_weight_meta(lm_head):
    """lm_head.weight for dtype / device / requires_grad reads; a packed head answers without decoding its weight."""
    head = packed_lm_head(lm_head)
    if head is None:
        return lm_head.weight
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
    # A quarter of the dense chunked CE's logits budget, so this loss never needs more scratch than the dense one.
    budget = _chunked_logprob._default_chunk_gb(device) * (1024 ** 3) / 4
    size = torch.empty((), dtype = dtype).element_size()
    # Per vocabulary column: float32 logits and the low precision exp per row, the decoded row and its decode scratch.
    per_column = (4 + size) * max(int(n_rows), 1) + (size + 4) * hidden_size
    chunk = int(budget // per_column)
    if chunk >= 256:
        chunk = chunk // 256 * 256
    return max(1, min(chunk, vocab_size))


def _chunk_softmax(z, local, m, s, t, multiply: float, divide: float, softcap: float, need_grad: bool, out_dtype):
    """One vocabulary chunk of float32 logits `z`: the online log-sum-exp update, the target logit, and (training)
    exp(z - new max) times the softcap derivative in z's input dtype for the hidden-state gradient. One compiled
    graph, so the chunk is read twice (max, then exp / sum / cast) instead of once per eager op."""
    if multiply:
        z = z * multiply
    if divide:
        z = z / divide
    if softcap:
        z = torch.tanh(z / softcap) * softcap
    width = z.shape[1]
    inside = (local >= 0) & (local < width)
    t = torch.where(inside, z.gather(1, local.clamp(0, width - 1).unsqueeze(1)).squeeze(1), t)
    new_m = torch.maximum(m, z.amax(1))
    alpha = torch.exp(m - new_m)
    e = torch.exp(z - new_m.unsqueeze(1))
    s = s * alpha + e.sum(1)
    if not need_grad:
        return None, new_m, s, t, alpha
    if softcap:
        e = e * (1.0 - (z / softcap) ** 2)
    return e.to(out_dtype), new_m, s, t, alpha


def _packed_head_pass(head, hidden, targets, dtype, chunk, multiply, divide, softcap, need_grad):
    """(per-row log-sum-exp, per-row target logit, d(sum of row losses)/d hidden in float32 or None)."""
    from unsloth_zoo.fused_losses.fused_linear import _addmm_fp32, _mm_fp32

    n, H = hidden.shape
    V = int(head.out_features)
    device = hidden.device
    m = torch.full((n,), float("-inf"), dtype = torch.float32, device = device)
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
    lse = m + torch.log(s)
    grad = None
    if need_grad:
        target_scale = torch.ones_like(t) if not softcap else 1.0 - (t / softcap) ** 2
        rows = head.unsloth_gather_rows(targets, dtype).float()
        grad = acc.div_(s.unsqueeze(1)).sub_(rows * target_scale.unsqueeze(1))
        del rows
        scale = (multiply or 1.0) / (divide or 1.0)
        if scale != 1.0:
            grad.mul_(scale)
    return lse, t, grad


class _PackedHeadCE(torch.autograd.Function):
    """sum(lse - target logit) / divisor over the labelled rows. The hidden-state gradient is built in forward
    (stored at `scale`, a GradScaler's, so half precision does not underflow); backward divides it back out."""

    @staticmethod
    def forward(ctx, hidden, head, targets, divisor, scale, dtype, chunk, multiply, divide, softcap):
        lse, t, grad = _packed_head_pass(head, hidden, targets, dtype, chunk, multiply, divide, softcap, True)
        loss = (lse - t).sum() / divisor
        grad = (grad * (scale / divisor)).to(hidden.dtype)
        ctx.save_for_backward(grad, scale)
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        grad, scale = ctx.saved_tensors
        factor = (grad_output.detach().float().reshape(()) / scale).to(grad.dtype)
        return grad * factor, None, None, None, None, None, None, None, None, None


@torch.compiler.disable
def packed_head_ce_loss(head, hidden_states, labels, mask = None, n_items = None, shift_labels = True,
                        scaling = None, kwargs = None):
    """unsloth_fused_ce_loss over a packed head (same shift / mask / n_items / scaling contract): only labelled rows
    are scored, one decoded vocabulary chunk at a time."""
    global _PACKED_HEAD_CE_CALLS
    _PACKED_HEAD_CE_CALLS += 1
    kwargs = kwargs or {}
    ignore_index = int(kwargs.get("ignore_index", -100))
    meta = head.unsloth_weight_meta()
    dtype = meta.dtype
    hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    if hidden.device != meta.device and meta.device.type != "meta":
        hidden = hidden.to(meta.device)
    targets = _chunked_logprob._ce_targets(labels.to(torch.long), mask, shift_labels, ignore_index, hidden.device)
    divisor = _chunked_logprob._ce_divisor(n_items, targets, ignore_index, hidden.device)
    V = int(head.out_features)
    bad = (targets != ignore_index) & ((targets < 0) | (targets >= V))
    if targets.is_cuda:
        torch._assert_async(torch.logical_not(bad.any()))
    elif bool(bad.any()):
        raise IndexError(f"Unsloth: cross entropy target {int(targets[bad][0])} is out of bounds for a vocabulary "
                         f"of {V} (ignore_index = {ignore_index}).")
    keep = (targets != ignore_index).nonzero().reshape(-1)
    rows = hidden.index_select(0, keep).to(dtype)
    targets = targets.index_select(0, keep)
    multiply = float(kwargs.get("logit_scale_multiply", 0.0) or 0.0)
    divide = float(kwargs.get("logit_scale_divide", 0.0) or 0.0)
    softcap = float(kwargs.get("logit_softcapping", 0.0) or 0.0)
    chunk = _vocab_chunk(rows.shape[0], V, rows.shape[1], dtype, rows.device)
    if rows.shape[0] == 0:
        # No labelled row: a zero loss that still reaches hidden_states, as the dense paths.
        return (hidden_states.sum() * 0.0).float()
    if not torch.is_grad_enabled() or not rows.requires_grad:
        with torch.no_grad():
            lse, t, _ = _packed_head_pass(head, rows.detach(), targets, dtype, chunk, multiply, divide, softcap,
                                          False)
        return (lse - t).sum() / divisor
    scale = scaling
    if hasattr(scale, "get_scale"):
        scale = scale.get_scale() if scale.is_enabled() else None
    scale = torch.as_tensor(1.0 if scale is None else scale, dtype = torch.float32, device = rows.device)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale).reshape(())
    return _PackedHeadCE.apply(rows, head, targets, divisor, scale, dtype, chunk, multiply, divide, softcap)
