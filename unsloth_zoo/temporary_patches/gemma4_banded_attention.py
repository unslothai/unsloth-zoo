# SPDX-License-Identifier: LGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
# Block-local O(S*w) SDPA: each w-sized query block attends its own and the previous key block.

import collections
import os
import sys
import torch
import torch.nn.functional as F
from torch.multiprocessing.reductions import StorageWeakRef

__all__ = []

_MASK_CACHE = {}    # (w, nb, device) -> (nb,1,w,2w) bool block mask


def _block_mask(w, nb, device):
    key = (w, nb, str(device))
    m = _MASK_CACHE.get(key)
    if m is not None:
        return m
    qi = torch.arange(w, device=device)[:, None]
    ki = torch.arange(2 * w, device=device)[None, :]
    base = (ki > qi) & (ki <= qi + w)                     # (w, 2w) local band
    m = base[None].expand(nb, w, 2 * w).clone()           # (nb, w, 2w)
    m[0] &= (torch.arange(2 * w, device=device)[None, :] >= w)  # block 0: drop phantom prev-block
    m = m[:, None]                                         # (nb, 1, w, 2w)
    # Bounded: varying sequence lengths make many (w, nb) keys.
    if len(_MASK_CACHE) >= 8:
        _MASK_CACHE.pop(next(iter(_MASK_CACHE)))
    _MASK_CACHE[key] = m
    return m


def _packed_documents(packed_seq_lengths):
    if packed_seq_lengths is None:
        return False
    numel = getattr(packed_seq_lengths, "numel", None)
    if callable(numel):
        return numel() > 1
    try:
        return len(packed_seq_lengths) > 1
    except TypeError:
        return True


def _mask_is_plain_band(mask, S, w, _block=1024, packed_seq_lengths=None):
    """True only if mask is exactly the causal+sliding band with no padding, or None without packed documents."""
    if mask is None:
        return not _packed_documents(packed_seq_lengths)
    if not torch.is_tensor(mask) or mask.dim() != 4:
        return False
    # Band check (.item(), attr mutation) breaks fullgraph; use original SDPA while compiling.
    if torch.compiler.is_compiling():
        return False
    # Inference tensors have no version counter, so they are keyed by (S, w) only.
    key = (S, w, None if mask.is_inference() else mask._version)
    cached = getattr(mask, "_unsloth_plain_band", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    # One block mask applies to every head, so per-head masks cannot be honoured.
    if mask.shape[1] != 1 or mask.shape[-2] != S or mask.shape[-1] != S:
        ok = False
    else:
        # Check every batch row: both kernels drop per-sample left padding.
        m = mask[:, 0]                                    # (B, S, S)
        # Row blocks avoid dense SxS bands; float in-band bias must be 0 else silently dropped.
        is_bool = m.dtype == torch.bool
        idx = torch.arange(S, device=m.device)
        ok = True
        for start in range(0, S, _block):
            rows = idx[start : start + _block]                                       # (br,)
            band = (idx[None, :] <= rows[:, None]) & (idx[None, :] > rows[:, None] - w)  # (br, S)
            msl = m[:, start : start + _block, :]                                     # (B, br, S)
            match = (msl == band) if is_bool else torch.where(band, msl == 0, msl <= -1e4)
            if not bool(match.all().item()):
                ok = False
                break
    try:
        mask._unsloth_plain_band = (key, ok)
    except Exception:
        pass
    return ok


def _banded_sdpa_core(query, key, value, w, scaling, dropout, num_key_value_groups):
    # query: (B,H,S,d)   key/value: (B,Hkv,S,d)
    B, H, S, d = query.shape
    Hkv = key.shape[1]
    if num_key_value_groups > 1:
        key = key[:, :, None].expand(B, Hkv, num_key_value_groups, S, d).reshape(B, H, S, d)
        value = value[:, :, None].expand(B, Hkv, num_key_value_groups, S, d).reshape(B, H, S, d)
    Sp = ((S + w - 1) // w) * w
    if Sp != S:
        query = F.pad(query, (0, 0, 0, Sp - S))
        key = F.pad(key, (0, 0, 0, Sp - S))
        value = F.pad(value, (0, 0, 0, Sp - S))
    nb = Sp // w
    qb = query.reshape(B, H, nb, w, d).permute(0, 2, 1, 3, 4).reshape(B * nb, H, w, d)
    kpad = F.pad(key, (0, 0, w, 0))                       # (B,H, w+Sp, d)
    vpad = F.pad(value, (0, 0, w, 0))
    kw = kpad.unfold(2, 2 * w, w).permute(0, 1, 2, 4, 3)  # (B,H,nb,2w,d)
    vw = vpad.unfold(2, 2 * w, w).permute(0, 1, 2, 4, 3)
    kw = kw.permute(0, 2, 1, 3, 4).reshape(B * nb, H, 2 * w, d)
    vw = vw.permute(0, 2, 1, 3, 4).reshape(B * nb, H, 2 * w, d)
    mask = _block_mask(w, nb, query.device)
    mask = mask.expand(B, nb, 1, w, 2 * w).reshape(B * nb, 1, w, 2 * w)
    out = F.scaled_dot_product_attention(qb, kw, vw, attn_mask=mask, dropout_p=dropout, scale=scaling)
    out = out.reshape(B, nb, H, w, d).permute(0, 2, 1, 3, 4).reshape(B, H, Sp, d)[:, :, :S]
    return out.transpose(1, 2).contiguous()               # (B,S,H,d) to match sdpa_attention_forward


_PACKED_DOC_ENGAGED = [0]


class _Known:
    """What the host already read from a tensor. Compiled blocks and checkpoint replays hand each layer a new tensor
    object over the same memory, without our attributes, and reading it again waits for the GPU."""
    def __init__(self, size=16):
        self.entries = collections.deque(maxlen=size)

    def _same(self, tensor):
        trees = sys.modules.get("torch._inductor.cudagraph_trees")
        if trees is not None and trees.get_obj(trees.local, "tree_manager_containers"):
            raise RuntimeError("CUDA graphs write their next outputs into the same memory without a new version")
        # The weak reference keeps the address of a freed storage from being used again, but not its memory.
        layout = (tensor.storage_offset(), tensor.shape, tensor.stride(), tensor.dtype, tensor._version)
        return StorageWeakRef(tensor.untyped_storage()), layout

    def get(self, tensor, key=None):
        try:
            storage, layout = self._same(tensor)
        except Exception:
            return None  # not safe to keep, such as an inference tensor, which has no version
        for known, its_layout, its_key, value in tuple(self.entries):
            if its_layout == layout and its_key == key and known == storage:
                return value
        return None

    def put(self, tensor, value, key=None):
        try:
            self.entries.appendleft((*self._same(tensor), key, value))
        except Exception:
            pass


_KNOWN_LENGTHS, _KNOWN_MASKS = _Known(), _Known()


def _packed_lengths(packed_seq_lengths):
    # Cached: one host sync per batch.
    is_tensor = torch.is_tensor(packed_seq_lengths)
    version = packed_seq_lengths._version if is_tensor and not packed_seq_lengths.is_inference() else None
    cached = getattr(packed_seq_lengths, "_unsloth_lengths_tuple", None)
    # A producer's own tuple has no version.
    if cached is not None and getattr(packed_seq_lengths, "_unsloth_lengths_version", version) == version:
        return cached
    if is_tensor:
        lengths = _KNOWN_LENGTHS.get(packed_seq_lengths)
        if lengths is None:
            lengths = tuple(int(x) for x in packed_seq_lengths.reshape(-1).tolist())
            _KNOWN_LENGTHS.put(packed_seq_lengths, lengths)
    else:
        lengths = tuple(int(x) for x in packed_seq_lengths)
    try:
        packed_seq_lengths._unsloth_lengths_tuple = lengths
        packed_seq_lengths._unsloth_lengths_version = version
    except Exception:
        pass
    return lengths


def _mask_is_block_causal(mask, lengths, w, _block=1024):
    T = sum(lengths)
    if (not torch.is_tensor(mask) or mask.dim() != 4 or mask.shape[0] != 1 or mask.shape[1] != 1
            or mask.shape[-2] != T or mask.shape[-1] != T or min(lengths, default=0) <= 0):
        return False
    try:
        key = (lengths, w, mask._version)
    except RuntimeError:
        key = None  # inference tensors have no version: always recheck
    cached = getattr(mask, "_unsloth_block_causal", None)
    if key is not None and cached is not None and cached[0] == key:
        return cached[1]
    known = _KNOWN_MASKS.get(mask, (lengths, w))
    if known is not None:
        return known
    device = mask.device
    segment = torch.repeat_interleave(
        torch.arange(len(lengths), device=device),
        torch.tensor(lengths, device=device),
    )
    idx = torch.arange(T, device=device)
    m = mask[0, 0]
    is_bool = m.dtype == torch.bool
    ok = True
    for start in range(0, T, _block):
        rows = idx[start : start + _block]
        allowed = (segment[rows, None] == segment[None, :]) & (idx[None, :] <= rows[:, None])
        if w:
            allowed &= idx[None, :] > rows[:, None] - w
        msl = m[start : start + _block]
        match = (msl == allowed) if is_bool else torch.where(allowed, msl == 0, msl <= -1e4)
        if not bool(match.all().item()):
            ok = False
            break
    if key is not None:
        try:
            mask._unsloth_block_causal = (key, ok)
        except Exception:
            pass
        _KNOWN_MASKS.put(mask, ok, (lengths, w))
    return ok


def _packed_document_sdpa(query, key, value, mask, packed_seq_lengths, w, scaling, num_key_value_groups,
                          batch_equal_lengths=None):
    """Returns None unless `mask` is exactly the block-causal mask of the packed row."""
    if query.shape[0] != 1 or key.shape[2] != query.shape[2]:
        return None
    lengths = _packed_lengths(packed_seq_lengths)
    if not lengths or not _mask_is_block_causal(mask, lengths, w):
        return None
    if batch_equal_lengths is None:
        batch_equal_lengths = os.environ.get("UNSLOTH_GEMMA4_PACKED_BATCH", "1") != "0"
    if num_key_value_groups > 1:
        # enable_gqa would put fp32 on the math kernel.
        key = key.repeat_interleave(num_key_value_groups, dim=1)
        value = value.repeat_interleave(num_key_value_groups, dim=1)
    outs, start, i, n_docs = [], 0, 0, len(lengths)
    while i < n_docs:
        # Batch consecutive equal-length documents; attention stays per document.
        L, j = lengths[i], i + 1
        while batch_equal_lengths and j < n_docs and lengths[j] == L:
            j += 1
        n = j - i
        q, k, v = (x[:, :, start : start + n * L] for x in (query, key, value))
        if n > 1:
            q, k, v = (x.unflatten(2, (n, L)).transpose(1, 2).flatten(0, 1) for x in (q, k, v))
        if w and L > w:
            r = torch.arange(L, device=query.device)
            band = (r[None, :] <= r[:, None]) & (r[None, :] > r[:, None] - w)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=band, scale=scaling)
        else:
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scaling)
        if n > 1:
            o = o.unflatten(0, (1, n)).transpose(1, 2).flatten(2, 3)
        outs.append(o)
        start += n * L
        i = j
    _PACKED_DOC_ENGAGED[0] += 1
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)
