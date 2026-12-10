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

"""Exact attention with one learnable sink logit per head on top of the plain flash kernel (no custom kernel).

With Z = sum_k exp(s_qk) and L = log Z the kernel's logsumexp, the sink softmax is
    softmax([s_q, sink])[:-1] = softmax(s_q) * Z / (Z + exp(sink)) = softmax(s_q) * sigmoid(L - sink),
so O_sink = O * w with w = sigmoid(L - sink), one scalar per (row, head).

Backward, with g = dO_sink and r = rowsum(g * O_sink):
- the kernel's backward gets dO = g * w and out = O_sink. It forms D = rowsum(dO * out) = w * r, while the exact
  D for O plus the logsumexp term is rowsum(dO * O) - dL = r - r * (1 - w) = w * r, so dq, dk, dv are exact;
- d sink = -sum over rows of r * (1 - w).
"""

__all__ = [
    "flash_attention_with_sink",
    "flash_sink_attention_available",
    "flash_attention_with_sink_or_none",
    "FLASH_SINK_STATS",
]

import os
import weakref
import torch
from packaging.version import Version

aten = torch.ops.aten

# Engagement counters, for tests and A/B runs.
FLASH_SINK_STATS = {"dense": 0, "varlen": 0, "fallback": 0}
# Why a call stayed on flex (cheap: one dict increment per layer call that does not engage).
FLASH_SINK_SKIPS = {}


def _skip(reason):
    FLASH_SINK_SKIPS[reason] = FLASH_SINK_SKIPS.get(reason, 0) + 1
    return None


def _flash_ops_have_window():
    try:
        fwd = {a.name for a in aten._flash_attention_forward.default._schema.arguments}
        bwd = {a.name for a in aten._flash_attention_backward.default._schema.arguments}
    except Exception:
        return False
    return "window_size_left" in fwd and "window_size_left" in bwd


_HAS_WINDOW = _flash_ops_have_window()
# torch < 2.7 returns the varlen logsumexp padded as (B, H, max_seqlen), not (H, total): padded batches stay on flex.
_VARLEN_LSE_PACKED = Version(torch.__version__).release[:2] >= (2, 7)


def _sink_weight(lse, sinks, varlen):
    # lse: dense (B, H, S), varlen (H, T); returns fp32 w shaped like the output's (..., H, 1).
    s = sinks.float()
    if varlen:
        return torch.sigmoid(lse - s.unsqueeze(-1)).transpose(0, 1).unsqueeze(-1)
    return torch.sigmoid(lse - s.view(1, -1, 1)).transpose(1, 2).unsqueeze(-1)


def _rescale_forward(out, lse, sinks, varlen: bool):
    return (out.float() * _sink_weight(lse, sinks, varlen)).to(out.dtype)


def _rescale_backward(grad_out, out, lse, sinks, varlen: bool):
    # One pass over grad_out / out: the kernel's dO = g * w and d sink = -sum_rows rowsum(g * O_sink) * (1 - w).
    w = _sink_weight(lse, sinks, varlen)
    g = grad_out.float()
    r = (g * out.float()).sum(-1, keepdim = True)
    dsinks = -(r * (1.0 - w)).reshape(-1, sinks.shape[0]).sum(0)
    return (g * w).to(out.dtype), dsinks


# Fused (one kernel each way): eager elementwise passes cost more than the attention kernel at short windows.
# Built at import (torch.compile is lazy): filling a cache inside the Function's forward is a side effect that
# splits the graph under torch.compile.
if os.environ.get("UNSLOTH_FLASH_SINK_EAGER", "0") == "1":
    _FUSED = {"fwd": _rescale_forward, "bwd": _rescale_backward}
else:
    _FUSED = {
        "fwd": torch.compile(_rescale_forward, dynamic = True, fullgraph = True),
        "bwd": torch.compile(_rescale_backward, dynamic = True, fullgraph = True),
    }


def _window_kwargs(window_left):
    if window_left is None:
        return {}
    return {"window_size_left": int(window_left), "window_size_right": 0}


class _FlashSinkAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, sinks, cu_seqlens, max_q, max_k, scale, window_left):
        # One cu_seqlens for queries and keys (self attention). Passed and saved once: the same tensor given twice to a
        # Function splits the graph under torch.compile.
        out, lse, rng_state, unused, _ = aten._flash_attention_forward(
            q, k, v, cu_seqlens, cu_seqlens, max_q, max_k, 0.0, True, False,
            scale = scale, **_window_kwargs(window_left),
        )
        varlen = cu_seqlens is not None
        out = _FUSED["fwd"](out, lse, sinks, varlen)
        ctx.save_for_backward(q, k, v, out, lse, sinks, cu_seqlens, rng_state, unused)
        ctx.args = (max_q, max_k, scale, window_left, varlen)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse, sinks, cu_seqlens, rng_state, unused = ctx.saved_tensors
        max_q, max_k, scale, window_left, varlen = ctx.args
        grad_scaled, dsinks = _FUSED["bwd"](grad_out, out, lse, sinks, varlen)
        dq, dk, dv = aten._flash_attention_backward(
            grad_scaled, q, k, v, out, lse, cu_seqlens, cu_seqlens, max_q, max_k, 0.0, True,
            rng_state, unused, scale = scale, **_window_kwargs(window_left),
        )
        dsinks = dsinks.to(sinks.dtype) if ctx.needs_input_grad[3] else None
        return dq, dk, dv, dsinks, None, None, None, None, None


def flash_attention_with_sink(q, k, v, sinks, scale = None, sliding_window = None,
                              cu_seqlens = None, max_seqlen = None):
    """Causal sink attention. Dense: q (B, S, H, D), k / v (B, S, H_kv, D). Packed: (T, H, D) with cu_seqlens (int32,
    [n + 1]) and max_seqlen (int). sliding_window W keeps keys with q - k < W (as transformers and the flex path).
    Returns the output in the layout of q."""
    window_left = None
    if type(sliding_window) is int and sliding_window > 0:
        window_left = sliding_window - 1
    if cu_seqlens is None:
        return _FlashSinkAttention.apply(q, k, v, sinks, None, q.shape[1], k.shape[1], scale, window_left)
    return _FlashSinkAttention.apply(q, k, v, sinks, cu_seqlens, max_seqlen, max_seqlen, scale, window_left)


def _env_mode():
    return os.environ.get("UNSLOTH_FLASH_SINK_ATTENTION", "auto").strip().lower()


# auto mode: compute capabilities where fwd + bwd was measured no slower than flex (gpt-oss shapes, 512 to 16k).
# True: every layer. "full": full-attention layers only (L4, RTX 5090: windows of 128 were 2-8% slower; flex skips whole blocks).
_AUTO_CAPABILITIES = {(8, 0): True, (8, 9): "full", (12, 0): "full"}


def _auto_policy(device):
    return _AUTO_CAPABILITIES.get(tuple(torch.cuda.get_device_capability(device)), False)


def flash_sink_attention_available(q, head_dim, dropout = 0.0):
    """auto: CUDA (not ROCm) devices in _AUTO_CAPABILITIES; 1 / on: any CUDA sm80+ device and every layer;
    0 / off: never."""
    mode = _env_mode()
    if mode in ("0", "off", "false", "no"):
        return False
    if not _HAS_WINDOW or not q.is_cuda or torch.version.hip is not None:
        return False
    if q.dtype not in (torch.float16, torch.bfloat16) or dropout:
        return False
    if head_dim > 256 or head_dim % 8 != 0:
        return False
    if torch.are_deterministic_algorithms_enabled():
        return False
    if mode in ("1", "on", "true", "yes", "force"):
        return torch.cuda.get_device_capability(q.device)[0] >= 8
    return _auto_policy(q.device) is not False


# Per padding mask: (weakref to the mask, its _version, result). One host sync per new mask, not per layer.
_MASK_CACHE = [None, -1, None]


@torch.compiler.disable
def _padding_layout(attention_mask, q_len):
    """None: no padding (dense path). False: padding the flex path treats differently (fallback).
    Else (keep, cu_seqlens, max_seqlen) for the packed path. Left or right padding only: a row of
    zeros then ones then zeros keeps identical outputs for every real token."""
    ref, version, result = _MASK_CACHE
    if ref is not None and ref() is attention_mask and version == attention_mask._version:
        return result
    mask = attention_mask
    if mask.dim() != 2 or mask.shape[-1] != q_len:
        result = False
    else:
        mask = mask.to(torch.bool)
        lengths = mask.sum(1, dtype = torch.int32)
        bsz = mask.shape[0]
        # Contiguous ones per row: starts (0 -> 1 edges) at most one.
        edges = (mask[:, 1:] & ~mask[:, :-1]).sum(1) + mask[:, 0].to(torch.int64)
        stats = torch.stack([lengths.min().to(torch.int64), lengths.max().to(torch.int64), edges.max()]).tolist()
        min_len, max_len, max_runs = stats
        if min_len == q_len:
            result = None
        elif max_runs > 1 or min_len == 0:
            result = False
        else:
            keep = mask.reshape(-1).nonzero().squeeze(-1)
            cu = torch.zeros(bsz + 1, dtype = torch.int32, device = mask.device)
            torch.cumsum(lengths, 0, out = cu[1:])
            result = (keep, cu, int(max_len))
    try:
        _MASK_CACHE[:] = [weakref.ref(attention_mask), attention_mask._version, result]
    except TypeError:
        _MASK_CACHE[:] = [None, -1, None]
    return result


def flash_attention_with_sink_or_none(self_attn, query, key, value, attention_mask = None, dropout = 0.0):
    """Training sink attention for (B, H, S, D) query / key / value from a causal LM layer with `sinks`; returns
    (B, S, H, D) like flex_attention_with_sink, or None when the flex path must be used."""
    bsz, n_heads, q_len, head_dim = query.shape
    if key.shape[-2] != q_len:
        return _skip("kv_len")
    if not flash_sink_attention_available(query, head_dim, dropout):
        return _skip(f"unavailable:{query.dtype}:{query.device.type}:{head_dim}:{dropout}")
    sinks = self_attn.sinks
    scale = getattr(self_attn, "scaling", None) or getattr(self_attn, "scale", None)
    sliding_window = getattr(self_attn, "sliding_window", None)
    if type(sliding_window) is int and 0 < sliding_window < q_len and _env_mode() == "auto" \
        and _auto_policy(query.device) == "full":
        return _skip("window")
    layout = None
    if attention_mask is not None:
        if not isinstance(attention_mask, torch.Tensor):
            FLASH_SINK_STATS["fallback"] += 1
            return None
        layout = _padding_layout(attention_mask, q_len)
        if layout is False:
            FLASH_SINK_STATS["fallback"] += 1
            return None
        if layout is not None and not _VARLEN_LSE_PACKED:
            FLASH_SINK_STATS["fallback"] += 1
            return _skip("varlen_lse_layout")
    q = query.transpose(1, 2)
    k = key.transpose(1, 2)
    v = value.transpose(1, 2)
    if layout is None:
        FLASH_SINK_STATS["dense"] += 1
        return flash_attention_with_sink(q, k, v, sinks, scale = scale, sliding_window = sliding_window)
    keep, cu_seqlens, max_seqlen = layout
    FLASH_SINK_STATS["varlen"] += 1
    n_kv = k.shape[2]
    q = q.reshape(bsz * q_len, n_heads, head_dim).index_select(0, keep)
    k = k.reshape(bsz * q_len, n_kv, head_dim).index_select(0, keep)
    v = v.reshape(bsz * q_len, n_kv, head_dim).index_select(0, keep)
    out = flash_attention_with_sink(
        q, k, v, sinks, scale = scale, sliding_window = sliding_window,
        cu_seqlens = cu_seqlens, max_seqlen = max_seqlen,
    )
    full = out.new_zeros(bsz * q_len, n_heads, head_dim).index_copy(0, keep, out)
    return full.view(bsz, q_len, n_heads, head_dim)
