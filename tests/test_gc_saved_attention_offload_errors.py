# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""UNSLOTH_GC_SAVE_ATTENTION=offload failure paths, on CPU with the host copies faked: a reload that
cannot allocate falls back to recompute, and a failed offload returns every pooled block it took."""
import gc
import types

import pytest
import torch
import torch.nn.functional as F

G = pytest.importorskip("unsloth_zoo.gradient_checkpointing")
from unsloth_zoo import saved_attention as SA  # noqa: E402

B, S, H, D = 2, 32, 2, 16
DM = H * D


def _make(n_layers = 3, seed = 0):
    g = torch.Generator().manual_seed(seed)
    params = [[(torch.randn(DM, DM, generator = g) * 0.1).requires_grad_() for _ in range(4)] for _ in range(n_layers)]
    return params, torch.randn(B, S, DM, generator = g)


def _layer(weights):
    wq, wk, wv, wo = weights

    def forward(h):
        q, k, v = ((h @ w).view(B, S, H, D).transpose(1, 2) for w in (wq, wk, wv))
        a = SA.saved_attention_call(lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal = True), q, k, v)
        return h + a.transpose(1, 2).reshape(B, S, DM) @ wo
    return forward


def _run(params, x):
    for w in params:
        for p in w:
            p.grad = None
    h = x.clone().requires_grad_()
    for w in params:
        h = G.UnslothCheckpointFunction.apply(_layer(w), True, h)
    loss = h.float().pow(2).mean()
    loss.backward()
    return loss.detach(), [p.grad.clone() for w in params for p in w]


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.delenv("UNSLOTH_GC_SAVE_ATTENTION", raising = False)
    monkeypatch.setenv("UNSLOTH_DISABLE_PINNED_MEMORY", "1")
    monkeypatch.setenv("UNSLOTH_DISABLE_DOUBLE_BUFFER", "1")
    G._double_buffer_disabled.cache_clear()
    G.initialize_unsloth_gradient_checkpointing(torch.float32)
    monkeypatch.setattr(G, "MINIMUM_SIZE", 1 << 62)
    monkeypatch.setattr(SA, "_AUTO_ACTIVE", [False])
    SA.SAVED_ATTENTION_STATS.clear()
    yield
    SA.release_saved_attention_host_pool()
    SA.SAVED_ATTENTION_STATS.clear()


def _reference(monkeypatch, params, x):
    monkeypatch.setenv("UNSLOTH_GC_SAVE_ATTENTION", "0")
    out = _run(params, x)
    monkeypatch.setenv("UNSLOTH_GC_SAVE_ATTENTION", "offload")
    SA.SAVED_ATTENTION_STATS.clear()
    return out


def _fake_offload(monkeypatch, fail_at = None, error = None):
    """Host copies are clones; reload number ``fail_at`` (1-based) raises ``error`` before it allocates."""
    calls = []

    def copy(t, plan):
        return SA._OnHost(t.clone(), t.device, None, None, SA._HOST_POOL_EPOCH[0], True)

    def to_device(item):
        if not isinstance(item, SA._OnHost) or item.host is None:
            return item
        calls.append(item)
        if len(calls) == fail_at:
            raise error
        return item.host.clone()

    monkeypatch.setattr(SA, "_offloadable", lambda t: isinstance(t, torch.Tensor))
    monkeypatch.setattr(SA, "_plan_host", lambda t, require_pinned: SA._PRIVATE)
    monkeypatch.setattr(SA, "_copy_to_host", copy)
    monkeypatch.setattr(SA, "_to_device", to_device)
    return calls


def _close(a, b):
    torch.testing.assert_close(a[0], b[0], rtol = 1e-5, atol = 1e-6)
    for x, y in zip(a[1], b[1]):
        torch.testing.assert_close(x, y, rtol = 1e-4, atol = 1e-6)


def test_offload_reload_success_reuses_every_layer(monkeypatch):
    params, x = _make()
    reference = _reference(monkeypatch, params, x)
    calls = _fake_offload(monkeypatch)
    _close(_run(params, x), reference)
    stats = SA.SAVED_ATTENTION_STATS
    assert stats["reused"] == 3 and stats["reload_oom"] == 0 and len(calls) > 0


# 1: the last layer's demanded reload fails on its first output; 2: on its logsumexp, after the
# output was already reloaded (a partial reload the fallback must drop).
@pytest.mark.parametrize("fail_at", [1, 2])
def test_reload_allocation_oom_recomputes_attention(monkeypatch, fail_at):
    params, x = _make()
    reference = _reference(monkeypatch, params, x)
    _fake_offload(monkeypatch, fail_at, torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2 MiB"))
    _close(_run(params, x), reference)
    stats = SA.SAVED_ATTENTION_STATS
    assert stats["reload_oom"] == 1 and stats["reused"] == 2 and stats["unmatched"] == 0


def test_reload_error_that_is_not_oom_still_raises(monkeypatch):
    params, x = _make()
    _reference(monkeypatch, params, x)
    _fake_offload(monkeypatch, 1, RuntimeError("CUDA error: an illegal memory access was encountered"))
    with pytest.raises(RuntimeError, match = "illegal memory access"):
        _run(params, x)


def _pool(monkeypatch):
    monkeypatch.setattr(SA, "_HOST_POOL", {})
    monkeypatch.setattr(SA, "_HOST_USE", {})
    monkeypatch.setattr(SA, "_HOST_REFUSED", set())
    monkeypatch.setattr(SA, "_block_pinned", lambda block: True)
    monkeypatch.setattr(SA, "_offloadable", lambda t: isinstance(t, torch.Tensor))
    monkeypatch.setattr(SA, "_dense", lambda t: True)
    monkeypatch.setattr(SA, "_new_block", lambda n: torch.empty(n, dtype = torch.uint8))


_N = 1 << 20  # fp32 elements: 4 MiB outputs, exact pool buckets


def _entry():
    return [("f", "sig", (torch.ones(_N), torch.ones(_N), torch.ones(_N)))]


def _fake_copy(monkeypatch, fail_at = None):
    """Mirrors _copy_to_host's ownership: a failed copy returns its own block before raising."""
    copies = []

    def copy(t, plan):
        copies.append(plan)
        block, ready, epoch = plan
        if len(copies) == fail_at:
            SA._give_block(t.device.index, block, ready, epoch)
            raise RuntimeError("copy failed")
        return SA._OnHost(t.clone(), types.SimpleNamespace(index = t.device.index), block, None, epoch, True)

    monkeypatch.setattr(SA, "_copy_to_host", copy)
    return copies


def _held(index):
    return SA._HOST_USE.get(index, [0])[0]


def test_failed_offload_plan_returns_the_blocks_it_took(monkeypatch):
    _pool(monkeypatch)
    _fake_copy(monkeypatch)
    real = SA._plan_host
    planned = []

    def plan(t, require_pinned):
        planned.append(t)
        if len(planned) == 3:
            raise RuntimeError("pinned host allocation failed")
        return real(t, require_pinned)

    monkeypatch.setattr(SA, "_plan_host", plan)
    entry = _entry()
    with pytest.raises(RuntimeError, match = "pinned host allocation failed"):
        SA._offload_entry(entry)
    assert _held(None) == 0 and SA.host_pool_bytes() == 2 * 4 * _N
    assert all(isinstance(t, torch.Tensor) for t in entry[0][2])


def test_failed_offload_copy_returns_the_unused_blocks(monkeypatch):
    _pool(monkeypatch)
    copies = _fake_copy(monkeypatch, fail_at = 2)
    entry = _entry()
    with pytest.raises(RuntimeError, match = "copy failed"):
        SA._offload_entry(entry)
    # The failed copy returned its own block and the discarded first host copy queues its block: once
    # the queue drains, every block is back in the pool and nothing stays charged.
    gc.collect()
    with SA._HOST_POOL_LOCK:
        SA._drain_returns_locked([])
    assert len(copies) == 2 and _held(None) == 0 and SA.host_pool_bytes() == 3 * 4 * _N


def test_refused_offload_returns_blocks_and_success_keeps_them(monkeypatch):
    _pool(monkeypatch)
    copies = _fake_copy(monkeypatch)
    real = SA._plan_host
    monkeypatch.setattr(SA, "_plan_host", lambda t, req: None if t.numel() == 2 else real(t, req))
    refused = [("f", "sig", (torch.ones(_N), torch.ones(2)))]
    assert SA._offload_entry(refused, require_pinned = True) == 0
    assert copies == [] and _held(None) == 0 and SA.host_pool_bytes() == 4 * _N
    entry = _entry()
    assert SA._offload_entry(entry) == 3 * 4 * _N
    assert len(copies) == 3 and _held(None) == 3 * 4 * _N and SA.host_pool_bytes() == 0
    assert all(isinstance(o, SA._OnHost) for o in entry[0][2])


def test_copy_that_fails_before_copying_returns_its_block(monkeypatch):
    _pool(monkeypatch)
    t = torch.ones(_N)
    plan = SA._plan_host(t, False)
    assert plan is not SA._PRIVATE and _held(None) == 4 * _N

    def no_stream(device):
        raise RuntimeError("side stream failed")

    monkeypatch.setattr(SA, "_side_stream", no_stream)
    with pytest.raises(RuntimeError, match = "side stream failed"):
        SA._copy_to_host(t, plan)
    assert _held(None) == 0 and SA.host_pool_bytes() == 4 * _N
