# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os

import torch

from unsloth_zoo import rocm_flex_static as _rocm_flex_static

__all__ = [
    "SPARSE_ATTN_STATS",
    "sparse_skip_full_enabled",
    "sparse_flex_enabled",
    "sparse_flex_opted_in",
    "sparse_indexer_chunked_enabled",
    "record_sparse_attn",
    "reset_sparse_attn_stats",
    "additive_bias_present",
    "probe_flex_backward",
]

SPARSE_ATTN_STATS = {}
_BIAS_SEEN = {}
_BACKWARD_OK = set()
_ROCM_STATIC_FLEX = _rocm_flex_static.rocm_flex_static_enabled()
_PROBING = [0]


def sparse_skip_full_enabled():
    return os.environ.get("UNSLOTH_SPARSE_ATTN_SKIP_FULL", "1") != "0"


def sparse_flex_enabled():
    return os.environ.get("UNSLOTH_SPARSE_ATTN_FLEX", "1") != "0"


def sparse_flex_opted_in(family):
    return sparse_flex_enabled() and os.environ.get(f"UNSLOTH_SPARSE_ATTN_FLEX_{family.upper()}", "0") == "1"


def sparse_indexer_chunked_enabled():
    return os.environ.get("UNSLOTH_SPARSE_INDEXER_CHUNKED", "1") != "0"


def record_sparse_attn(kind, model_type):
    if torch.compiler.is_compiling() or _PROBING[0]:
        return
    counts = SPARSE_ATTN_STATS.setdefault(kind, {})
    counts[model_type] = counts.get(model_type, 0) + 1


def reset_sparse_attn_stats():
    SPARSE_ATTN_STATS.clear()


def additive_bias_present(mask, visible, kind = None):
    """The check syncs the host, so graph capture reuses the answer per kind and shape; unseen shapes return True."""
    key = (kind, mask.device, mask.dtype, tuple(mask.shape))
    if mask.is_cuda and torch.cuda.is_current_stream_capturing():
        if _BIAS_SEEN.get(key) is False:
            torch._assert_async(
                ~(visible & (mask != 0)).any(), "Unsloth: finite attention-mask bias in a CUDA graph captured without one",
            )
            return False
        return True
    found = bool((visible & (mask != 0)).any())
    # Sticky: one biased call keeps captured calls of that kind and shape on the bias kernel.
    _BIAS_SEEN[key] = found or _BIAS_SEEN.get(key, False)
    return found


def _same(tensor):
    return tensor


def _detached(tensor):
    # A failed probe backward leaves its graph unfreed: an op saving its output would hold itself.
    return tensor.detach()


def probe_flex_backward(key, fn, args):
    """Probes backward so a flex failure raises in the caller's try, not in loss.backward()."""
    if torch.compiler.is_compiling() or not torch.is_grad_enabled():
        return
    tensors = [a for a in args if isinstance(a, torch.Tensor)]
    if _ROCM_STATIC_FLEX and tensors and _rocm_flex_static._affected_device(tensors[0].device):
        key = (key, tuple(t.shape[-2] for t in tensors[:3]))
    if key in _BACKWARD_OK:
        return
    if not any(t.requires_grad for t in tensors):
        return
    if any(t.is_cuda for t in tensors) and torch.cuda.is_current_stream_capturing():
        return
    # One alias per tensor: a repeated input stays repeated for dynamo's guards.
    aliases = {id(t): t.detach().requires_grad_(t.requires_grad) for t in tensors}
    probe = [aliases[id(a)] if isinstance(a, torch.Tensor) else a for a in args]
    inputs = [t for t in aliases.values() if t.requires_grad]
    _PROBING[0] += 1
    try:
        # Shields the probe from active checkpoint pack hooks.
        with torch.autograd.graph.saved_tensors_hooks(_detached, _same):
            out = fn(*probe)
            torch.autograd.grad(out, inputs, torch.zeros_like(out), allow_unused = True)
    finally:
        _PROBING[0] -= 1
    _BACKWARD_OK.add(key)
