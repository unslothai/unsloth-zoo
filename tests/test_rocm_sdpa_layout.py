# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import types

import pytest
import torch
import torch.compiler.config
import torch.nn.functional as F
from torch import _meta_registrations

from unsloth_zoo import rocm_sdpa_layout as layout
from unsloth_zoo.torch_config import set_torch_config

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
    set_torch_config(config, "cache_key_tag", "mine")
    yield copy
    set_torch_config(config, "cache_key_tag", tag)  # on every thread, for the tests after this one


def _view(batch, heads, tokens, transposed):
    if transposed:
        return torch.empty(batch, tokens, heads, DIM, device = "meta").transpose(1, 2)
    return torch.empty(batch, heads, tokens, DIM, device = "meta")


def _strides(tensors):
    return [[stride for size, stride in zip(t.shape, t.stride()) if size != 1] for t in tensors]


def _grads(fn, t):
    return fn(t, t, t, t, t, None, None, None, t.shape[2], t.shape[2], 0.0, True, None, None)


@pytest.mark.parametrize("transposed", [False, True])
@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("heads", [1, HEADS])
@pytest.mark.parametrize("tokens", [1, TOKENS])
def test_the_layout_is_the_one_the_kernel_allocates(fresh, tokens, heads, batch, transposed):
    shape = (batch, heads, tokens, DIM)
    dense = [_view(*shape[:3], transposed)]
    if heads > 1:
        dense.append(_view(batch, 2, tokens, transposed)[:, :, None].expand(-1, -1, heads // 2, -1, -1).reshape(shape))
    batch_view = _view(1, heads, tokens, transposed).expand(shape)
    one_head = _view(batch, 1, tokens, transposed).expand(shape)
    before = [_strides(_grads(fresh, t)) for t in dense]
    layout.fix_flash_backward_layout(torch)
    assert [_strides(_grads(fresh, t)) for t in dense] == before
    for t in (*dense, batch_view, one_head):
        kernel = torch.empty_like(t.transpose(1, 2)).transpose(1, 2)
        assert _strides(_grads(fresh, t)) == _strides([kernel] * 3)


def test_only_the_wrong_rule_is_replaced_and_the_disk_cache_tagged(fresh):
    wrong = layout._key_gradient_strides(torch, fresh) != (96, 4, 32, 1)
    assert layout.fix_flash_backward_layout(torch) == layout.fix_flash_backward_layout(torch) == wrong
    tag = "mine," + layout._CACHE_TAG if wrong else "mine"
    assert torch.compiler.config.cache_key_tag == os.environ["TORCH_COMPILE_CACHE_KEY_TAG"] == tag


@pytest.mark.parametrize("broken", ["tag_inductor_cache", "_key_gradient_strides"])
def test_false_means_that_torch_keeps_its_rule(fresh, monkeypatch, broken):
    if layout._key_gradient_strides(torch, fresh) == (96, 4, 32, 1):
        pytest.skip("the rule of this torch is right")
    code, strides = fresh.__code__, layout._key_gradient_strides

    def fail(*args):
        if len(args) < 2 or args[1].__code__ is not code:
            raise RuntimeError
        return strides(*args)
    monkeypatch.setattr(layout, broken, fail)
    assert layout.fix_flash_backward_layout(torch) is False and fresh.__code__ is code


def test_a_repaired_torch_is_left_alone(monkeypatch):
    def fn(
        grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k, max_q, max_k, dropout_p, is_causal,
        philox_seed, philox_offset, scale = None,
    ):
        return tuple(torch.empty(t.transpose(1, 2).shape, device = t.device).transpose(1, 2) for t in (query, key, value))
    code = fn.__code__
    monkeypatch.setattr(_meta_registrations, "meta__scaled_dot_product_flash_backward", fn)
    assert not layout.fix_flash_backward_layout(torch) and fn.__code__ is code


def _short(grad_out, query, key):
    return grad_out


def _more(
    grad_out, query, key, value, out, logsumexp, cum_seq_q, cum_seq_k, max_q, max_k, dropout_p, is_causal,
    philox_seed, philox_offset, scale = None, *, window = None,
):
    return tuple(torch.empty_like(t) for t in (query, key, value))


@pytest.mark.parametrize("fn", [_short, _more])
def test_another_signature_is_left_alone(monkeypatch, fn):
    code = fn.__code__
    monkeypatch.setattr(_meta_registrations, "meta__scaled_dot_product_flash_backward", fn)
    assert not layout.fix_flash_backward_layout(torch) and fn.__code__ is code


def test_a_torch_without_the_rule(monkeypatch):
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
