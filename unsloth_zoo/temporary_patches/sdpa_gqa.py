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

# Pre torch 2.14 mem-efficient rejects enable_gqa and flash rejects fp32, so GQA SDPA falls to math; repeat k/v instead,
# unless SDPA would run the enable_gqa call on cuDNN, which takes GQA natively.

import functools
import torch

__all__ = []

try:
    from .misc import _flash_sdpa_accepts
except Exception:
    _flash_sdpa_accepts = None


def _flash_takes_gqa(query, key, attn_mask, dropout_p):
    if attn_mask is not None or _flash_sdpa_accepts is None or not torch.backends.cuda.flash_sdp_enabled():
        return False
    # SDPA is on the autocast cast list, so autocast decides the kernel dtype.
    if torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
    else:
        dtype = query.dtype
    if dtype not in (torch.float16, torch.bfloat16):
        return False
    return _flash_sdpa_accepts(
        query.device, dtype, query.shape[1], key.shape[1], query.shape[-1], dropout_p, query.requires_grad,
    )


def _efficient_takes(query, key, value, attn_mask, dropout_p, is_causal, enable_gqa):
    # The eligibility checks read the current device's properties, so ask on the query's card.
    if query.is_cuda and query.device.index is not None and query.device.index != torch.cuda.current_device():
        with torch.cuda.device(query.device):
            return _efficient_takes_here(query, key, value, attn_mask, dropout_p, is_causal, enable_gqa)
    return _efficient_takes_here(query, key, value, attn_mask, dropout_p, is_causal, enable_gqa)


def _efficient_takes_here(query, key, value, attn_mask, dropout_p, is_causal, enable_gqa):
    try:
        try:
            params = torch.backends.cuda.SDPAParams(query, key, value, attn_mask, dropout_p, is_causal, enable_gqa)
        except TypeError:
            # torch 2.4: six-argument SDPAParams.
            if enable_gqa:
                return False
            params = torch.backends.cuda.SDPAParams(query, key, value, attn_mask, dropout_p, is_causal)
        return torch.backends.cuda.can_use_efficient_attention(params, False) is True
    except Exception:
        return False


def _torch_version_at_least(major, minor):
    try:
        return tuple(int(x) for x in torch.__version__.split(".")[:2]) >= (major, minor)
    except Exception:
        return False


# torch 2.8 added the GQA head count check to the cuDNN SDPA gate; 2.5 - 2.7 pass mismatched heads unchecked.
_CUDNN_GATE_CHECKS_GQA = _torch_version_at_least(2, 8)


def _cudnn_takes_gqa(query, key, value, attn_mask, dropout_p, is_causal, scale):
    if not _CUDNN_GATE_CHECKS_GQA:
        return False
    try:
        if not torch.backends.cuda.cudnn_sdp_enabled():
            return False
        from torch.nn.attention import SDPBackend
        args = (query, key, value, attn_mask, dropout_p, is_causal)
        # The arch checks read the current device's properties, so ask on the query's card.
        if query.device.index is not None and query.device.index != torch.cuda.current_device():
            with torch.cuda.device(query.device):
                choice = torch._fused_sdp_choice(*args, scale = scale, enable_gqa = True)
        else:
            choice = torch._fused_sdp_choice(*args, scale = scale, enable_gqa = True)
        return choice == int(SDPBackend.CUDNN_ATTENTION)
    except Exception:
        return False


def make_gqa_sdpa(scaled_dot_product_attention = None):
    # None: read torch's SDPA per call, so a wrapper installed later (ROCm guard) still applies.
    functional = torch.nn.functional

    @torch.compiler.disable(recursive = True)
    def gqa_sdpa(query, key, value, attn_mask, dropout_p, is_causal, scale, groups):
        sdpa = functional.scaled_dot_product_attention if scaled_dot_product_attention is None else scaled_dot_product_attention
        if groups != 1 and query.is_cuda and torch.backends.cuda.mem_efficient_sdp_enabled() and \
            not _flash_takes_gqa(query, key, attn_mask, dropout_p) and \
            not _efficient_takes(query, key, value, attn_mask, dropout_p, is_causal, True) and \
            not _cudnn_takes_gqa(query, key, value, attn_mask, dropout_p, is_causal, scale):
            b, h_kv, s_kv, d = key.shape
            key_r = key[:, :, None].expand(b, h_kv, groups, s_kv, d).reshape(b, h_kv * groups, s_kv, d)
            value_r = value[:, :, None].expand(b, h_kv, groups, s_kv, value.shape[-1]).reshape(b, h_kv * groups, s_kv, value.shape[-1])
            if _efficient_takes(query, key_r, value_r, attn_mask, dropout_p, is_causal, False):
                return sdpa(
                    query, key_r, value_r, attn_mask = attn_mask, dropout_p = dropout_p, is_causal = is_causal, scale = scale,
                )
            # Rejected: free the repeated copies before the fallback runs (math GQA repeats k/v itself).
            del key_r, value_r
        return sdpa(
            query, key, value, attn_mask = attn_mask, dropout_p = dropout_p, is_causal = is_causal, scale = scale,
            enable_gqa = groups != 1,
        )
    return gqa_sdpa


def _packed_lengths(packed_seq_lengths):
    # Kept on the tensor: one host sync per batch, not per layer.
    cached = getattr(packed_seq_lengths, "_unsloth_lengths_tuple", None)
    if cached is None:
        cached = packed_seq_lengths.reshape(-1).tolist() if torch.is_tensor(packed_seq_lengths) else packed_seq_lengths
        cached = tuple(int(x) for x in cached)
        try:
            packed_seq_lengths._unsloth_lengths_tuple = cached
        except Exception:
            pass
    return tuple(x for x in cached if x > 0)


@functools.lru_cache(maxsize = 4)
@torch.inference_mode(False)  # kept for training steps, whose backward saves the indices
def _packed_groups(lengths, device):
    """[(documents, longest, index of each padded cell)], and where each token of the row ends up in them. Documents of
    a similar length share a batch (at most a third padding); the causal mask keeps the right padding out."""
    starts, total = [], 0
    for length in lengths:
        starts.append(total)
        total += length
    groups, back, offset, i = [], torch.empty(total, dtype = torch.long), 0, 0
    order = sorted(range(len(lengths)), key = lambda d: -lengths[d])
    while i < len(order):
        longest, j = lengths[order[i]], i + 1
        while j < len(order) and 3 * lengths[order[j]] >= 2 * longest: j += 1
        begin = torch.tensor([starts[d] for d in order[i:j]])[:, None]
        size = torch.tensor([lengths[d] for d in order[i:j]])[:, None]
        step = torch.arange(longest)[None]
        cells = begin + step.expand(j - i, -1)
        inside = step < size
        back[cells[inside]] = offset + inside.reshape(-1).nonzero()[:, 0]
        groups.append((j - i, longest, torch.where(inside, cells, begin).reshape(-1).to(device)))
        offset += (j - i) * longest
        i = j
    return groups, back.to(device)


def has_packed_documents(packed_seq_lengths):
    """More than one document in the row, without a host sync."""
    if packed_seq_lengths is None: return False
    return (packed_seq_lengths.numel() if isinstance(packed_seq_lengths, torch.Tensor) else len(packed_seq_lengths)) > 1


def make_packed_sdpa(sdpa, window_mask, padding_mask):
    """Causal attention inside each document of a packed row, which comes without a mask (flash_attention_2) or with one
    of the whole row; another mask than the plain packed one is used as it is.
    sdpa: a make_gqa_sdpa(); window_mask(q_len, kv_len, sliding_window, device): the mask past the sliding window;
    padding_mask(mask, query, key, sliding_window): the full mask of a 2D one."""

    from .gemma4_banded_attention import _mask_is_block_causal

    @torch.compiler.disable(recursive = True)
    def packed_sdpa(query, key, value, mask, packed_seq_lengths, sliding_window, dropout_p, scale, groups):
        lengths, total = _packed_lengths(packed_seq_lengths), query.shape[2]
        if mask is not None and mask.shape == (1, total) and key.shape[2] == total and bool(mask[0, :sum(lengths)].all()):
            mask = None  # a 2D mask that hides only the padded tail
        if mask is not None and not (key.shape[2] == total and _mask_is_block_causal(mask, lengths, sliding_window)):
            if mask.dim() == 2: mask = padding_mask(mask, query, key, sliding_window)
            if mask.dtype != torch.bool: mask = mask.to(query.dtype)
            return sdpa(query, key, value, mask, dropout_p, False, scale, groups)
        if query.shape[0] != 1 or key.shape[2] != total or sum(lengths) > total:
            raise ValueError(
                f"Unsloth: packed_seq_lengths {sum(lengths)} tokens do not fit a row of shape {tuple(query.shape)}."
            )
        # A collator may pad the row: its tail is one more document.
        if sum(lengths) < total: lengths = lengths + (total - sum(lengths),)
        batches, back = _packed_groups(lengths, query.device)
        outputs = []
        for documents, longest, cells in batches:
            q, k, v = (
                x[0].index_select(1, cells).unflatten(1, (documents, longest)).transpose(0, 1)
                for x in (query, key, value)
            )
            window = None
            if sliding_window is not None and longest > sliding_window:
                window = window_mask(longest, longest, sliding_window, query.device)
            out = sdpa(q, k, v, window, dropout_p, window is None and longest > 1, scale, groups)
            outputs.append(out.transpose(0, 1).flatten(1, 2))
        return torch.cat(outputs, dim = 1).index_select(1, back)[None]
    return packed_sdpa
