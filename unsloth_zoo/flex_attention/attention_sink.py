# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

__all__ = [
    "flex_attention_with_sink",
    "old_flex_attention_with_sink",
    "is_flex_attention_decoding",
    "flex_attention_with_sink_decoding",
    "flex_attention_add_sinks",
    "flex_attention_with_sink_inference",
    "flash_attention_left_padded",
]

import torch
import functools
import math
import torch.nn.functional as F
from .utils import (
    create_block_mask_cached,
    create_block_mask,
    compiled_create_block_mask,
    reused_compiled_create_block_mask,
    _flex_attention as uncompiled_flex_attention,
    flex_attention,
    PREFILL_KERNEL_OPTIONS,
    decode_kernel_options,
    decode_kernel_kwargs,
    FlexAttentionCache,
    FLEX_LSE_KWARGS,
    flex_output_and_lse,

    causal_mask,
    generate_causal_mask_with_padding,
    generate_decoding_causal_mask_with_padding,

    generate_sliding_window_mask,
    generate_sliding_window_mask_with_padding,
    generate_decoding_sliding_window_mask_with_padding,

    generate_causal_mask_with_valid_tokens,
    generate_sliding_window_mask_with_valid_tokens,

    generate_causal_mask_with_documents,
    generate_sliding_window_mask_with_documents,
)

try:
    from unsloth_zoo.gpt_oss_decode_fused import (
        fused_decode_ok as _fused_decode_ok,
        sink_scale_output as _sink_scale_output,
    )
except Exception:
    def _fused_decode_ok(x):
        return False
    _sink_scale_output = None

def causal_mask_with_sink(batch, head, q_idx, kv_idx):
    # +1 on q_idx since the first column is the sink token
    causal_mask = (q_idx + 1) >= kv_idx
    sink_first_column = kv_idx == 0
    return causal_mask | sink_first_column
pass

@functools.lru_cache
def generate_sliding_window_with_sink(window_size: int):
    def sliding_window(batch, head, q_idx, kv_idx):
        causal_mask = (q_idx + 1) >= kv_idx
        # Official PyTorch attends 1 extra token; HF and GPT OSS attend only 128, not 128+1.
        windowed_mask = (q_idx + 1) - kv_idx < window_size
        sink_first_column = kv_idx == 0
        return (causal_mask & windowed_mask) | sink_first_column
    sliding_window.__name__ = sliding_window.__doc__ = f"sliding_window_{window_size}_sink"
    return sliding_window
pass

@functools.lru_cache
def generate_sink_score_mod(sink_weights : torch.Tensor):
    def sink_score_mod(score, batch, head, q_idx, kv_idx):
        return torch.where(
            kv_idx == 0,
            sink_weights[head].to(score.dtype) + 0.0, # Add +0 to allow gradients
            score,
        )
    return sink_score_mod
pass


def old_flex_attention_with_sink(
    self_attn,
    query,
    key,
    value,
    attention_mask = None,
    scale = None,
    sliding_window = None,
    compile = True,
):
    """One sink token; training only, since inference breaks KV cache absolute positioning."""
    if not self_attn.training:
        raise NotImplementedError("Unsloth: This version of flex attention only works for training")
    assert getattr(self_attn, "sinks", None) is not None, "Unsloth: self_attn must have sinks"
    sink_weights = self_attn.sinks
    enable_gqa = getattr(self_attn, "num_key_value_groups", 1) != 1
    scale = getattr(self_attn, "scaling", None) or getattr(self_attn, "scale", None) or scale

    bsz, heads_Q, qlen_Q, dim = query.shape
    _, heads_KV, qlen_KV, _ = key.shape

    # Add K and V with a row of 0s to allow sinks to be placed there
    key_padded   = torch.cat([key  .new_zeros(bsz, heads_KV, 1, dim), key],   dim = 2)
    value_padded = torch.cat([value.new_zeros(bsz, heads_KV, 1, dim), value], dim = 2)

    sliding_window = sliding_window or getattr(self_attn, "sliding_window", None)
    mask_mod = \
        generate_sliding_window_with_sink(sliding_window) \
        if type(sliding_window) is int and sliding_window != 0 else \
        causal_mask_with_sink
    score_mod = generate_sink_score_mod(sink_weights)
    block_mask = compiled_create_block_mask(mask_mod, None, None, qlen_Q, qlen_KV+1, device = key.device) # +1 for padding
    attn_output = (flex_attention if compile else uncompiled_flex_attention)(
        query,
        key_padded,
        value_padded,
        block_mask = block_mask,
        score_mod = score_mod,
        enable_gqa = enable_gqa,
        scale = scale,
        kernel_options = PREFILL_KERNEL_OPTIONS,
    )
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output
pass


def is_flex_attention_decoding(self_attn, query):
    if query.dim() == 4:
        bsz, heads_Q, qlen_Q, dim = query.shape
    else:
        bsz, qlen_Q, dim = query.shape
    is_training = self_attn.training
    has_flex_cache = hasattr(self_attn, "_flex_attention_cache")
    if is_training or (
        not is_training and (not has_flex_cache or qlen_Q != 1)
    ):
        return False
    return True
pass


_PEER_COPY_STREAMS = {}


def _mask_for_capture(attention_mask, device):
    """Under CUDA capture, refuses a host mask and copies a peer-GPU mask so the graph replays the copy."""
    if device.type != "cuda" or attention_mask.device.type not in ("cpu", "cuda"):
        return attention_mask
    # is_current_stream_capturing asks about the current device's stream: ask about the query device's.
    with torch.cuda.device(device):
        capturing = torch.cuda.is_current_stream_capturing()
    if not capturing:
        return attention_mask
    source = attention_mask.device
    if source.type == "cuda" and source.index is None:
        source = torch.device("cuda", torch.cuda.current_device())
    # A host copy breaks capture; without peer access the replay could copy a stale temporary.
    if source.type == "cpu" or attention_mask.layout != torch.strided or \
            not torch.cuda.can_device_access_peer(source.index, device.index):
        raise RuntimeError(
            f"Unsloth: attention_mask is on {attention_mask.device} but the query is on {device}. A CUDA graph "
            f"capture cannot copy it; move the mask to {device} before warm-up and capture."
        )
    # A copy on the legacy default stream invalidates the capture, so use a side stream.
    if torch.cuda.current_stream(source) != torch.cuda.default_stream(source):
        return attention_mask.to(device)
    stream = _PEER_COPY_STREAMS.get(source.index)
    if stream is None:
        stream = _PEER_COPY_STREAMS[source.index] = torch.cuda.Stream(device = source)
    with torch.cuda.stream(stream):
        return attention_mask.to(device)


def _peer_mask_to_device(attention_mask: torch.Tensor, device: torch.device) -> torch.Tensor:
    attention_mask = _mask_for_capture(attention_mask, device)
    return attention_mask if attention_mask.device == device else attention_mask.to(device)


def _register_peer_mask_op():
    # A trace cannot check for a capture, so an opaque op does it at run time without a graph break.
    try:
        return torch.ops.unsloth_zoo.flex_peer_mask_to_device   # registered by an earlier load of this module
    except Exception:
        pass
    try:
        op = torch.library.custom_op("unsloth_zoo::flex_peer_mask_to_device", mutates_args = ())(_peer_mask_to_device)
        op.register_fake(lambda attention_mask, device: torch.empty_like(attention_mask, device = device))
        return torch.ops.unsloth_zoo.flex_peer_mask_to_device
    except Exception:
        return None


_PEER_MASK_TO_DEVICE = _register_peer_mask_op()


def _mask_to_query_device(attention_mask, device):
    if not torch.compiler.is_compiling():
        return _mask_for_capture(attention_mask, device)
    if _PEER_MASK_TO_DEVICE is None:
        return attention_mask
    return _PEER_MASK_TO_DEVICE(attention_mask, device)


def _padding_start_on_device(attention_mask: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Under capture, copy the mask before argmax, as a source-side argmax would not replay."""
    captured = _mask_for_capture(attention_mask, device)
    if captured is not attention_mask:
        return captured.to(torch.int64).argmax(1)
    # int64 since argmax rejects bool masks (TRL PPO).
    return attention_mask.to(torch.int64).argmax(1).to(device)


def _register_padding_start_op():
    try:
        return torch.ops.unsloth_zoo.flex_peer_padding_start
    except Exception:
        pass
    try:
        op = torch.library.custom_op("unsloth_zoo::flex_peer_padding_start", mutates_args = ())(_padding_start_on_device)
        op.register_fake(lambda attention_mask, device: attention_mask.new_empty(
            attention_mask.shape[:1], dtype = torch.int64, device = device))
        return torch.ops.unsloth_zoo.flex_peer_padding_start
    except Exception:
        return None


_PEER_PADDING_START = _register_padding_start_op()


def _padding_start_to_query_device(attention_mask, device):
    if not torch.compiler.is_compiling():
        return _padding_start_on_device(attention_mask, device)
    if _PEER_PADDING_START is None:
        return attention_mask.to(torch.int64).argmax(1).to(device)
    return _PEER_PADDING_START(attention_mask, device)


def _document_block_mask(documents, sliding_window, q_len, device):
    window = sliding_window if type(sliding_window) is int and 0 < sliding_window < documents.max_seqlen else None
    key = (window, q_len, device)
    block_mask = documents.block_masks.get(key)
    if block_mask is None:
        document = documents.document.to(device)
        mask_mod = generate_causal_mask_with_documents(document) if window is None else \
            generate_sliding_window_mask_with_documents(window, document)
        # One row, and the mask never reads batch_idx or head_idx.
        block_mask = compiled_create_block_mask(mask_mod, None, None, q_len, q_len, device = device)
        documents.block_masks[key] = block_mask
    return block_mask

def flex_attention_with_sink(
    self_attn,
    query,
    key,
    value,
    attention_mask = None,
    scale = None,
    sliding_window = None,
    compile = True,
    has_static_cache = True,
    documents = None,
):
    """One attention sink (Efficient Streaming LMs paper); higher error than the old version, but does inference."""
    assert getattr(self_attn, "sinks", None) is not None, "Unsloth: self_attn must have sinks"
    sink_weights = self_attn.sinks
    enable_gqa = getattr(self_attn, "num_key_value_groups", 1) != 1
    scale = getattr(self_attn, "scaling", None) or getattr(self_attn, "scale", None) or scale

    bsz, heads_Q, qlen_Q, dim = query.shape
    _, heads_KV, qlen_KV, _ = key.shape

    sliding_window = sliding_window or getattr(self_attn, "sliding_window", None)
    is_training = self_attn.training
    mask_mod = None
    block_mask = None
    has_flex_cache = hasattr(self_attn, "_flex_attention_cache")
    if documents is not None:
        block_mask = _document_block_mask(documents, sliding_window, qlen_Q, key.device)
        mask_mod = causal_mask   # unused: the block mask carries its own
    elif attention_mask is not None and has_static_cache:
        if is_training or (
            not is_training and (not has_flex_cache or qlen_Q != 1)
        ):
            assert attention_mask.dim() == 2, f"Unsloth: Attention_mask has dim = {attention_mask.dim()}"
            if is_training and attention_mask.shape[-1] == qlen_KV == qlen_Q:
                if attention_mask.device != query.device:
                    attention_mask = _mask_to_query_device(attention_mask, query.device)
                # Training reads the whole mask (right padding, gaps, empty rows), kept a device input for graph replay.
                valid = attention_mask.to(device = query.device, dtype = torch.bool)
                mask_mod = \
                    generate_sliding_window_mask_with_valid_tokens(sliding_window, valid) \
                    if type(sliding_window) is int and sliding_window != 0 else \
                    generate_causal_mask_with_valid_tokens(valid)
            else:
                # Left padding (generation); int64 since argmax rejects bool masks (TRL PPO).
                if attention_mask.device != query.device:
                    padding_start_idx = _padding_start_to_query_device(attention_mask, query.device)
                else:
                    padding_start_idx = attention_mask.to(torch.int64).argmax(1).to(query.device)
                mask_mod = \
                    generate_sliding_window_mask_with_padding(sliding_window, padding_start_idx) \
                    if type(sliding_window) is int and sliding_window != 0 else \
                    generate_causal_mask_with_padding(padding_start_idx)
            if is_training:
                if has_flex_cache:
                    del self_attn._flex_attention_cache
            else:
                do_padding = torch.arange(max(qlen_Q, qlen_KV), device = query.device).repeat((bsz, 1)) < padding_start_idx.unsqueeze(0).T
                # Padded tokens need Q=1, K=-inf so exp(Q*K)=0; Q=K=0 would give exp(0)=1.
                query.transpose(2, 1)[do_padding[:, :qlen_Q ]] = 1
                key  .transpose(2, 1)[do_padding[:, :qlen_KV]] = -torch.inf
                value.transpose(2, 1)[do_padding[:, :qlen_KV]] = 0
                decoding_mask_mod = \
                    generate_decoding_sliding_window_mask_with_padding(sliding_window, padding_start_idx) \
                    if type(sliding_window) is int and sliding_window != 0 else \
                    generate_decoding_causal_mask_with_padding(padding_start_idx)
                self_attn._flex_attention_cache = FlexAttentionCache(key, decoding_mask_mod, sliding_window)
        else:
            block_mask = self_attn._flex_attention_cache(key)
        pass
    pass
    if mask_mod is None:
        mask_mod = \
            generate_sliding_window_mask(sliding_window) \
            if type(sliding_window) is int and sliding_window != 0 else \
            causal_mask
        # These masks never read batch or head, so one B = H = None block mask serves all layers and replays.
        if block_mask is None:
            block_mask = reused_compiled_create_block_mask(mask_mod, None, None, qlen_Q, qlen_KV, device = key.device)
    if block_mask is None:
        # Left padding masks read padding_start_idx[batch_idx] but never head_idx: keep B, broadcast H.
        block_mask = compiled_create_block_mask(mask_mod, bsz, None, qlen_Q, qlen_KV, device = key.device)

    attn_output, logsumexp = flex_output_and_lse((flex_attention if compile else uncompiled_flex_attention)(
        query,
        key,
        value,
        block_mask = block_mask,
        score_mod = None,
        enable_gqa = enable_gqa,
        scale = scale,
        kernel_options = PREFILL_KERNEL_OPTIONS,
        **FLEX_LSE_KWARGS, # log(sum(exp(xi)))
    ))

    sink_scale = torch.sigmoid(logsumexp - self_attn.sinks.unsqueeze(1))

    attn_output = attn_output * sink_scale.unsqueeze(-1).to(attn_output.dtype)

    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output
pass

# @torch.compile(mode = 'reduce-overhead') is left off here because it fails sometimes.
def flex_attention_with_sink_decoding(
    self_attn,
    query,
    key,
    value,
    scale = None,
):
    assert getattr(self_attn, "sinks", None) is not None, "Unsloth: self_attn must have sinks"
    enable_gqa = getattr(self_attn, "num_key_value_groups", 1) != 1
    scale = getattr(self_attn, "scaling", None) or getattr(self_attn, "scale", None) or scale
    block_mask = self_attn._flex_attention_cache(key)
    attn_output, logsumexp = flex_output_and_lse(flex_attention(
        query,
        key,
        value,
        block_mask = block_mask,
        score_mod = None,
        enable_gqa = enable_gqa,
        scale = scale,
        **decode_kernel_kwargs(),
        **FLEX_LSE_KWARGS,
    ))
    return attn_output, logsumexp
pass

def flex_attention_with_sink_inference(self_attn, query, key, value, block_mask, scale = None):
    """Padding, unwritten cache slots and the window live in the mask; Q, K, V and the cache are never written."""
    enable_gqa = getattr(self_attn, "num_key_value_groups", 1) != 1
    if scale is None:
        scale = getattr(self_attn, "scaling", None) or getattr(self_attn, "scale", None)
    q_len, kv_len = block_mask.seq_lengths
    if key.shape[-2] > kv_len:
        # Static cache slots past the mask (transformers 5.x on torch < 2.11).
        key, value = key[:, :, :kv_len], value[:, :, :kv_len]
    elif key.shape[-2] < kv_len:
        block_mask = block_mask._adjust(q_len, key.shape[-2])
    # Longer queries can have no valid flex_decoding config (#2100), so they force the main kernel.
    kwargs = {"kernel_options": decode_kernel_options() if query.shape[-2] == 1 else PREFILL_KERNEL_OPTIONS}
    if query.shape[-2] == 1:
        # Inductor picks flex_decoding only for a static batch, so mark dim 0 static; recompiles per batch size.
        for x in (query, key, value):
            torch._dynamo.mark_static(x, 0)
    attn_output, logsumexp = flex_output_and_lse(flex_attention(
        query,
        key,
        value,
        block_mask = block_mask,
        score_mod = None,
        enable_gqa = enable_gqa,
        scale = scale,
        **kwargs,
        **FLEX_LSE_KWARGS,
    ))
    # A row with no visible key has lse = -inf, so its sink scale (and output) is 0.
    if _fused_decode_ok(attn_output):
        out = _sink_scale_output(attn_output, logsumexp, self_attn.sinks)
        if out is not None:
            return out
    sink_scale = torch.sigmoid(logsumexp.float() - self_attn.sinks.float().unsqueeze(1))
    attn_output = attn_output * sink_scale.unsqueeze(-1).to(attn_output.dtype)
    return attn_output.transpose(1, 2).contiguous()
pass

def flex_attention_add_sinks(
    self_attn,
    attn_output,
    logsumexp,
):
    logsumexp -= self_attn.sinks.unsqueeze(1)
    sink_scale = torch.sigmoid(logsumexp, out = logsumexp)
    attn_output *= sink_scale.unsqueeze(-1).to(attn_output.dtype)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output
pass

def flash_attention_left_padded(
    self_attn,
    query_states,
    key_states,
    value_states,
    attention_mask,
    is_causal = True,
    window_size_left = None,
    dropout_p = 0.0,
    scale = None,
):
    assert attention_mask.dtype in (torch.int32, torch.int64, torch.bool)
    device = query_states.device

    bsz, qlen = attention_mask.shape
    n_heads = self_attn.config.num_attention_heads
    n_kv_heads = getattr(self_attn.config, "num_key_value_heads", n_heads)
    head_dim = self_attn.head_dim

    bsz, heads_Q, qlen_Q, dim = query_states.shape
    _, heads_KV, qlen_KV, _ = key_states.shape

    Q = query_states.transpose(1, 2)
    K = key_states.transpose(1, 2)
    V = value_states.transpose(1, 2)

    seqlens = attention_mask.to(dtype=torch.int32, device=device).sum(dim=1)
    cu_seqlens = F.pad(seqlens.cumsum(0, dtype=torch.int32), (1, 0))
    max_seqlen = int(seqlens.max().item())

    flat_mask = attention_mask.reshape(-1).to(device=device)
    keep = flat_mask.nonzero(as_tuple=False).squeeze(-1)

    Q_flat = Q.reshape(bsz * qlen_Q,  n_heads,    head_dim)
    K_flat = K.reshape(bsz * qlen_KV, n_kv_heads, head_dim)
    V_flat = V.reshape(bsz * qlen_KV, n_kv_heads, head_dim)

    Q_unpad = Q_flat.index_select(0, keep).contiguous()
    K_unpad = K_flat.index_select(0, keep).contiguous()
    V_unpad = V_flat.index_select(0, keep).contiguous()

    if scale is None:
        scale = 1.0 / math.sqrt(head_dim)

    kwargs = dict( scale = scale,)
    if window_size_left is not None:
        kwargs["window_size_left"] = int(window_size_left)
        kwargs["window_size_right"] = 0  # causal right window

    """
    aten::_flash_attention_forward(
        Tensor query, Tensor key, Tensor value, Tensor?
        cum_seq_q, Tensor? cum_seq_k,
        SymInt max_q, SymInt max_k,
        float dropout_p, bool is_causal, bool return_debug_mask, *,
        float? scale=None,
        SymInt? window_size_left=None, SymInt? window_size_right=None,
        Tensor? seqused_k=None, Tensor? alibi_slopes=None) -> 
    (Tensor output, Tensor softmax_logsumexp, Tensor rng_state, Tensor unused, Tensor debug_attn_mask)
    """
    attn_output, logsumexp, rng_state, _, _ = torch.ops.aten._flash_attention_forward(
        query = Q_unpad,
        key = K_unpad,
        value = V_unpad,
        cum_seq_q = cu_seqlens,
        cum_seq_k = cu_seqlens, 
        max_q = max_seqlen,
        max_k = max_seqlen,
        dropout_p = float(dropout_p),
        is_causal = bool(is_causal),
        return_debug_mask = False,
        **kwargs
    )
    sink_scale = torch.sigmoid(logsumexp - self_attn.sinks.unsqueeze(1))
    attn_output = attn_output * sink_scale.unsqueeze(-1).transpose(0, 1).to(attn_output.dtype)

    out_flat = Q_flat.new_zeros((bsz * qlen_Q, n_heads, head_dim))
    out_flat[keep] = attn_output
    attn_output = out_flat.view(bsz, qlen_Q, n_heads, head_dim)

    attn_output = attn_output.contiguous()
    return attn_output
