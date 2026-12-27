# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""ROCm: compiled attention with one key / value head, repeated as a view, trains."""

import os
import types

import pytest
import torch
import torch.compiler.config
import torch.nn.functional as F
from torch import _meta_registrations

from unsloth_zoo import rocm_sdpa_layout as layout

HEADS, TOKENS, DIM = 8, 100, 64


@pytest.fixture
def fresh(monkeypatch):
    """torch's own function, copied, so that a test cannot change the one torch uses."""
    fn = _meta_registrations.meta__scaled_dot_product_flash_backward
    if fn.__code__ is layout._flash_backward.__code__:
        pytest.skip("already replaced in this process")
    copy = types.FunctionType(fn.__code__, fn.__globals__, fn.__name__, fn.__defaults__, fn.__closure__)
    monkeypatch.setattr(_meta_registrations, "meta__scaled_dot_product_flash_backward", copy)
    monkeypatch.setenv("TORCH_COMPILE_CACHE_KEY_TAG", "mine")
    config, tag = torch.compiler.config, torch.compiler.config.cache_key_tag
    config.cache_key_tag = "mine"
    yield copy
    config.cache_key_tag = tag


def _grads(fn, batch, kv, transposed):
    query = torch.empty(batch, TOKENS, HEADS, DIM, device = "meta").transpose(1, 2)
    key = torch.empty(batch, kv, TOKENS, DIM, device = "meta")
    if transposed:
        key = torch.empty(batch, TOKENS, kv, DIM, device = "meta").transpose(1, 2)
    key = key[:, :, None].expand(batch, kv, HEADS // kv, TOKENS, DIM).reshape(batch, HEADS, TOKENS, DIM)
    return key, fn(query, query, key, key, query, None, None, None, TOKENS, TOKENS, 0.0, True, None, None)


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("transposed", [False, True])
def test_only_repeated_views_get_another_layout(fresh, batch, transposed):
    before = {kv: [g.stride() for g in _grads(fresh, batch, kv, transposed)[1]] for kv in (2, HEADS)}
    assert layout.fix_flash_backward_layout(torch) and layout.fix_flash_backward_layout(torch)
    # Graphs cached on disk before are not loaded again, here and in compile workers.
    assert torch.compiler.config.cache_key_tag == os.environ["TORCH_COMPILE_CACHE_KEY_TAG"] == "mine," + layout._CACHE_TAG
    for kv, want in before.items():
        assert [g.stride() for g in _grads(fresh, batch, kv, transposed)[1]] == want
    key, (dq, dk, dv) = _grads(fresh, batch, 1, transposed)
    assert 0 in key.stride() and dk.shape == dv.shape == key.shape
    assert dq.stride() == dk.stride() == dv.stride() == (TOKENS * HEADS * DIM, DIM, HEADS * DIM, 1)


def test_a_repaired_torch_is_left_alone(monkeypatch):
    def fn(
        grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k, max_q, max_k, dropout_p, is_causal,
        philox_seed, philox_offset, scale = None,
    ):
        return tuple(torch.empty(t.transpose(1, 2).shape, device = t.device).transpose(1, 2) for t in (query, key, value))
    code = fn.__code__
    monkeypatch.setattr(_meta_registrations, "meta__scaled_dot_product_flash_backward", fn)
    assert not layout.fix_flash_backward_layout(torch) and fn.__code__ is code


def test_another_signature_is_left_alone(monkeypatch):
    def fn(grad_out, query, key):
        return grad_out
    monkeypatch.setattr(_meta_registrations, "meta__scaled_dot_product_flash_backward", fn)
    assert not layout.fix_flash_backward_layout(torch)
    monkeypatch.delattr(_meta_registrations, "meta__scaled_dot_product_flash_backward")
    assert not layout.fix_flash_backward_layout(torch)


@pytest.mark.skipif(not (torch.cuda.is_available() and torch.version.hip), reason = "needs a Radeon")
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("kv", [1, 2, HEADS])
def test_compiled_attention_has_the_gradients_of_the_eager_one(batch, kv):
    def attention(x, wq, wk, wv):
        q, k, v = ((x @ w).view(*x.shape[:2], h, DIM).transpose(1, 2) for w, h in ((wq, HEADS), (wk, kv), (wv, kv)))
        k, v = (t[:, :, None].expand(-1, -1, HEADS // kv, -1, -1).reshape(q.shape) for t in (k, v))
        return F.scaled_dot_product_attention(q, k, v, is_causal = True).transpose(1, 2).reshape(*x.shape[:2], -1)

    torch.manual_seed(0)
    x = torch.randn(batch, TOKENS, 64, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    W = [torch.randn(64, h * DIM, device = "cuda", dtype = torch.bfloat16, requires_grad = True) for h in (HEADS, kv, kv)]
    grads = []
    for run in (attention, torch.compile(attention, dynamic = True)):
        grads.append(torch.autograd.grad(run(x, *W).float().square().mean(), [x, *W]))
    for a, b in zip(*grads):
        assert (a.float() - b.float()).norm() < 0.01 * a.float().norm()
