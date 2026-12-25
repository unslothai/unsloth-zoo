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

"""Sink attention on the flash kernel: O * sigmoid(lse - sink); backward feeds it grad_out * w and out = O_sink, keeping dq/dk/dv exact."""

__all__ = [
    "flash_attention_with_sink",
    "flash_sink_attention_available",
    "flash_attention_with_sink_or_none",
    "packed_documents",
    "FLASH_SINK_STATS",
]

import os
import weakref
import torch
from packaging.version import Version
from unsloth_zoo.rocm_build import is_rocm_torch

aten = torch.ops.aten

FLASH_SINK_STATS = {"dense": 0, "varlen": 0, "fallback": 0}
FLASH_SINK_SKIPS = {}


def _count(table, key):
    # Eager only: Dynamo guards on the counter and recompiles on every call.
    if not torch.compiler.is_compiling():
        table[key] = table.get(key, 0) + 1


def _skip(reason):
    _count(FLASH_SINK_SKIPS, reason)
    return None


def _flash_ops_have_window():
    try:
        fwd = {a.name for a in aten._flash_attention_forward.default._schema.arguments}
        bwd = {a.name for a in aten._flash_attention_backward.default._schema.arguments}
    except Exception:
        return False
    return "window_size_left" in fwd and "window_size_left" in bwd


_HAS_WINDOW = _flash_ops_have_window()


def _flash_attention_built():
    # SDPA's flash gate first checks the build (USE_FLASH_ATTENTION); without it the native op throws (e.g. MSVC wheels).
    probe = getattr(torch.backends.cuda, "is_flash_attention_available", None)
    if probe is None:
        # torch < 2.5 has no build probe: None defers to SDPA's own flash gate on the first CUDA query.
        return None
    try:
        return bool(probe())
    except Exception:
        return False


# Build properties: computed once at import, so the gate stays a constant under torch.compile.
_FLASH_BUILT = _flash_attention_built()
# torch < 2.5 only: per device, whether SDPA's flash gate accepts a plain causal fp16 call. It is False when the build
# lacks FlashAttention (any OS) and on GPUs that release's kernel does not support.
_FLASH_RUNS_ON = {}


def _sdpa_flash_gate(device):
    # SDPA's gate reads the current device's properties, not the operands': make the probed device current.
    with torch.cuda.device(device):
        q = torch.zeros(1, 1, 8, 64, device = device, dtype = torch.float16)
        try:
            params = torch.backends.cuda.SDPAParams(q, q, q, None, 0.0, True)
        except TypeError:
            params = torch.backends.cuda.SDPAParams(q, q, q, None, 0.0, True, False)
        if torch.backends.cuda.flash_sdp_enabled():
            return bool(torch.backends.cuda.can_use_flash_attention(params, False))
        # The gate also checks the user's flash toggle: lift it for the probe only.
        torch.backends.cuda.enable_flash_sdp(True)
        try:
            return bool(torch.backends.cuda.can_use_flash_attention(params, False))
        finally:
            torch.backends.cuda.enable_flash_sdp(False)


@torch.compiler.disable
def _probe_flash_runs_on(index):
    try:
        ok = _sdpa_flash_gate(torch.device("cuda", index))
    except torch.cuda.OutOfMemoryError:
        return False   # transient: decline this call, probe again on the next
    except Exception:
        ok = False
    _FLASH_RUNS_ON[index] = ok
    return ok


def _flash_runs_on(device):
    # The cached read stays traceable (fullgraph compiles after a warm-up); only the uncached probe leaves the graph.
    index = device.index if device.index is not None else torch.cuda.current_device()
    ok = _FLASH_RUNS_ON.get(index)
    return _probe_flash_runs_on(index) if ok is None else ok
# hip may be unset on a +rocm tagged build.
_IS_ROCM = is_rocm_torch(torch)
# torch < 2.7 pads varlen lse to (B, H, max_seqlen): padded batches stay on flex.
_VARLEN_LSE_PACKED = Version(torch.__version__).release[:2] >= (2, 7)


def _sink_weight(lse, sinks, varlen):
    s = sinks.float()
    if varlen:
        return torch.sigmoid(lse - s.unsqueeze(-1)).transpose(0, 1).unsqueeze(-1)
    return torch.sigmoid(lse - s.view(1, -1, 1)).transpose(1, 2).unsqueeze(-1)


def _rescale_forward(out, lse, sinks, varlen: bool):
    return (out.float() * _sink_weight(lse, sinks, varlen)).to(out.dtype)


def _rescale_backward(grad_out, out, lse, sinks, varlen: bool):
    w = _sink_weight(lse, sinks, varlen)
    g = grad_out.float()
    r = (g * out.float()).sum(-1, keepdim = True)
    dsinks = -(r * (1.0 - w)).reshape(-1, sinks.shape[0]).sum(0)
    return (g * w).to(out.dtype), dsinks


# Fused: eager costs more than the kernel at short windows. Built at import: a lazy cache in forward splits the torch.compile graph.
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
        # Pass cu_seqlens once (it serves q and k): the same tensor passed twice splits the compile graph.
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
    """Causal sink attention on dense (B, S, H, D) or packed (T, H, D); keeps q - k < sliding_window, as flex does."""
    window_left = None
    if type(sliding_window) is int and sliding_window > 0:
        window_left = sliding_window - 1
    if cu_seqlens is None:
        return _FlashSinkAttention.apply(q, k, v, sinks, None, q.shape[1], k.shape[1], scale, window_left)
    return _FlashSinkAttention.apply(q, k, v, sinks, cu_seqlens, max_seqlen, max_seqlen, scale, window_left)


def _env_mode():
    return os.environ.get("UNSLOTH_FLASH_SINK_ATTENTION", "auto").strip().lower()


# Measured no slower than flex. "full": full-attention layers only; 128-wide windows were 2-8% slower on L4/RTX 5090.
_AUTO_CAPABILITIES = {(8, 0): True, (8, 9): "full", (12, 0): "full"}


def _auto_policy(device):
    return _AUTO_CAPABILITIES.get(tuple(torch.cuda.get_device_capability(device)), False)


def flash_sink_attention_available(q, head_dim, dropout = 0.0):
    mode = _env_mode()
    if mode in ("0", "off", "false", "no"):
        return False
    if not _HAS_WINDOW or _FLASH_BUILT is False or _IS_ROCM or not q.is_cuda:
        return False
    if _FLASH_BUILT is None and not _flash_runs_on(q.device):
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


_MASK_CACHE = [None, -1, -1, None]


# Stream ids without building torch.cuda.Stream objects (about 10 us per call through the public API).
_CURRENT_STREAM = getattr(torch._C, "_cuda_getCurrentStream", None)
_DEFAULT_STREAM = getattr(torch._C, "_cuda_getDefaultStream", None)


def _off_default_stream(device):
    # CUDA graph capture always runs on a side stream, and torch.cuda.graph / make_graphed_callables warm up on one.
    if device.type != "cuda":
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    try:
        return _CURRENT_STREAM(index)[0] != _DEFAULT_STREAM(index)[0]
    except Exception:
        return torch.cuda.current_stream(index) != torch.cuda.default_stream(index)


_MASK_STATS = [None, -1, None]


def _mask_stats(attention_mask):
    """(shortest, longest, most real-token runs, most pad-to-token steps) of a 2D mask's rows, from one host read."""
    # Inference tensors have no version counter.
    cacheable = not attention_mask.is_inference()
    if cacheable:
        ref, version, stats = _MASK_STATS
        if ref is not None and ref() is attention_mask and version == attention_mask._version:
            return stats
    mask = attention_mask.to(torch.bool)
    lengths = mask.sum(1)
    steps = (mask[:, 1:] & ~mask[:, :-1]).sum(1)
    stats = torch.stack([lengths.min(), lengths.max(), (steps + mask[:, 0]).max(), steps.max()]).tolist()
    if cacheable:
        try:
            _MASK_STATS[:] = [weakref.ref(attention_mask), attention_mask._version, stats]
        except TypeError:
            _MASK_STATS[:] = [None, -1, None]
    return stats


@torch.compiler.disable
def has_padding_before_tokens(attention_mask, device):
    if not isinstance(attention_mask, torch.Tensor) or attention_mask.dim() != 2 or attention_mask.numel() == 0:
        return False
    # Off the default stream (e.g. graph capture) the host can't read the mask, and a replay reuses one answer: keep it.
    if _off_default_stream(device):
        return True
    return _mask_stats(attention_mask)[3] > 0


@torch.compiler.disable
def _padding_layout(attention_mask, q_len, device = None):
    """Returns None (no padding), False (stay on flex: gaps, empty rows, side stream), or (keep, cu_seqlens, max_seqlen)
    for the packed path."""
    # The packed layout is read on the host from the mask's values, so a captured graph would replay it stale after the
    # mask changes (and could keep cached buffers this cache later frees): on a side stream keep flex, which reads the
    # mask on device. Side streams, not only an active capture, so the warm-up compiles the same flex path the capture
    # replays. Checked here, in eager, because Dynamo has no capture query: it holds under an enclosing torch.compile.
    if device is not None and _off_default_stream(device):
        return False
    # Inference tensors have no version counter; layouts built under inference_mode cannot be saved for backward.
    cacheable = not attention_mask.is_inference() and not torch.is_inference_mode_enabled()
    if cacheable:
        ref, version, cached_len, result = _MASK_CACHE
        if ref is not None and cached_len == q_len and ref() is attention_mask and version == attention_mask._version:
            return result
    mask = attention_mask
    if mask.dim() != 2 or mask.shape[-1] != q_len:
        result = False
    else:
        min_len, max_len, max_runs, _ = _mask_stats(attention_mask)
        if min_len == q_len:
            result = None
        elif max_runs > 1 or min_len == 0:
            result = False
        else:
            mask = mask.to(torch.bool)
            keep = mask.reshape(-1).nonzero().squeeze(-1)
            cu = torch.zeros(mask.shape[0] + 1, dtype = torch.int32, device = mask.device)
            torch.cumsum(mask.sum(1, dtype = torch.int32), 0, out = cu[1:])
            result = (keep, cu, int(max_len))
    if cacheable:
        try:
            _MASK_CACHE[:] = [weakref.ref(attention_mask), attention_mask._version, q_len, result]
        except TypeError:
            _MASK_CACHE[:] = [None, -1, -1, None]
    return result


class PackedDocuments:
    """The document borders of one packed row, for the flash path (cu_seqlens) and the flex path (document numbers)."""
    __slots__ = ("cu_seqlens", "max_seqlen", "document", "block_masks")

    def __init__(self, lengths, device):
        count = torch.tensor(lengths, dtype = torch.int64)
        self.max_seqlen = max(lengths)
        self.cu_seqlens = torch.nn.functional.pad(count.cumsum(0), (1, 0)).to(device = device, dtype = torch.int32)
        self.document = torch.repeat_interleave(torch.arange(len(lengths), dtype = torch.int32), count).to(device)
        self.block_masks = {}


_DOCUMENTS = [None, -1, None, None]


@torch.compiler.disable
def packed_documents(packed_seq_lengths, bsz, q_len, device):
    """PackedDocuments of a packed row, read from its document lengths once per batch. Tokens after the last document
    (padding up to a multiple) are a document of their own."""
    ref, version, key, result = _DOCUMENTS
    cacheable = not packed_seq_lengths.is_inference() and not torch.is_inference_mode_enabled()
    if cacheable and ref is not None and ref() is packed_seq_lengths and version == packed_seq_lengths._version \
        and key == (bsz, q_len, device):
        return result
    lengths = [n for n in packed_seq_lengths.reshape(-1).tolist() if n > 0]
    rest = q_len - sum(lengths)
    if bsz != 1 or rest < 0:
        raise ValueError(
            f"Unsloth: packed_seq_lengths hold {sum(lengths)} tokens, but the batch has {bsz} rows of {q_len} tokens."
        )
    result = PackedDocuments(lengths + [rest] * (rest > 0), device)
    if cacheable:
        _DOCUMENTS[:] = [weakref.ref(packed_seq_lengths), packed_seq_lengths._version, (bsz, q_len, device), result]
    return result


def flash_attention_with_sink_or_none(
    self_attn, query, key, value, attention_mask = None, dropout = 0.0, documents = None,
):
    bsz, n_heads, q_len, head_dim = query.shape
    if key.shape[-2] != q_len:
        return _skip("kv_len")
    if not flash_sink_attention_available(query, head_dim, dropout):
        return _skip(f"unavailable:{query.dtype}:{query.device.type}:{head_dim}:{dropout}")
    sinks = self_attn.sinks
    scale = getattr(self_attn, "scaling", None) or getattr(self_attn, "scale", None)
    sliding_window = getattr(self_attn, "sliding_window", None)
    longest = q_len if documents is None else documents.max_seqlen
    if type(sliding_window) is int and 0 < sliding_window < longest and _env_mode() == "auto" \
        and _auto_policy(query.device) == "full":
        return _skip("window")
    if documents is not None:
        if not _VARLEN_LSE_PACKED:
            _count(FLASH_SINK_STATS, "fallback")
            return _skip("varlen_lse_layout")
        _count(FLASH_SINK_STATS, "varlen")
        q, k, v = (x[0].transpose(0, 1) for x in (query, key, value))
        out = flash_attention_with_sink(
            q, k, v, sinks, scale = scale, sliding_window = sliding_window,
            cu_seqlens = documents.cu_seqlens, max_seqlen = documents.max_seqlen,
        )
        return out[None]
    layout = None
    if attention_mask is not None:
        if not isinstance(attention_mask, torch.Tensor):
            _count(FLASH_SINK_STATS, "fallback")
            return None
        layout = _padding_layout(attention_mask, q_len, query.device)
        if layout is False:
            _count(FLASH_SINK_STATS, "fallback")
            return None
        if layout is not None and not _VARLEN_LSE_PACKED:
            _count(FLASH_SINK_STATS, "fallback")
            return _skip("varlen_lse_layout")
    q = query.transpose(1, 2)
    k = key.transpose(1, 2)
    v = value.transpose(1, 2)
    if layout is None:
        _count(FLASH_SINK_STATS, "dense")
        return flash_attention_with_sink(q, k, v, sinks, scale = scale, sliding_window = sliding_window)
    keep, cu_seqlens, max_seqlen = layout
    # Mask may live on another device (device_map splits, CPU masks).
    if keep.device != query.device:
        keep, cu_seqlens = keep.to(query.device), cu_seqlens.to(query.device)
    _count(FLASH_SINK_STATS, "varlen")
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
