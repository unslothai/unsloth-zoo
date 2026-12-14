# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""The failure latch lookup keyed on the compressed slot count made Dynamo recompile per sequence length."""

import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo import sparse_attention as sa  # noqa: E402


@pytest.fixture
def window_gather(monkeypatch):
    monkeypatch.setattr(sa, "_FAILED", {})
    monkeypatch.delenv("UNSLOTH_SPARSE_ATTN_BACKEND", raising = False)
    # Output marker (+ 1000), not a Python side effect (Dynamo would guard on it).
    def gather(q, window_kv, compress_kv, compress_idxs, attn_sink, softmax_scale, window_size):
        return q * softmax_scale + 1000.0

    # Window calls only: the generic sparse_attn fallback must not reach the real vendored gather kernels.
    monkeypatch.setattr(sa, "_gather_eligible", lambda q, window = 0: window > 0)
    monkeypatch.setattr(sa, "_sparse_attn_window_gather", gather)


def _inputs(s, h = 2, d = 16):
    k = min(8, s // 2)
    q = torch.randn(1, s, h, d)
    win = torch.randn(1, s, d)
    kv = torch.randn(1, max(k, 1), d)
    idx = torch.zeros(1, s, k, dtype = torch.int32)
    return q, win, kv, idx, torch.randn(h)


def _compiled_frames(lengths):
    """(compiled frames, per call whether the gather path ran)."""
    from torch._dynamo.testing import CompileCounter
    torch._dynamo.reset()
    counter = CompileCounter()

    @torch.compile(backend = counter, dynamic = True)
    def f(q, win, kv, idx, sink):
        return sa.sparse_attn_window(q, win, kv, idx, sink, 0.5, 4)

    gathered = []
    for s in lengths:
        q, *rest = _inputs(s)
        out = f(q, *rest)
        gathered.append(torch.allclose(out, q * 0.5 + 1000.0))
    return counter.frame_count, gathered


def test_sequence_lengths_do_not_recompile(window_gather):
    frames, gathered = _compiled_frames([8, 10, 12, 14])
    assert all(gathered), "the compiled path never reached the backend: the test proves nothing"
    assert frames <= 2, f"{frames} compiles for 4 sequence lengths"


def test_a_latched_backend_stays_off_under_compile(window_gather):
    q = _inputs(10)[0]
    sa._FAILED[sa._failure_key("gather", q, ("window", 4, 5))] = "boom"
    _, gathered = _compiled_frames([10, 12])
    assert not any(gathered), "a latched gather failure must keep the compiled path off gather"
