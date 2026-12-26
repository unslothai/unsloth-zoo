# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A layer-major window refuses new graphs: every layer's flex attention must still run after the standard retry."""
import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo import block_swap_layer_major as lm, sparse_attention as sa  # noqa: E402
from unsloth_zoo.flex_attention import sparse_blocks as sb  # noqa: E402
from unsloth_zoo.temporary_patches import deepseek_v4_sparse_flex as dv4, sparse_attention_flex as saf  # noqa: E402

LAYERS = 3
pytestmark = pytest.mark.skipif(not hasattr(torch.compiler, "set_stance"), reason = "needs torch.compile stances")


def _dsa(monkeypatch, flex):
    return sb._FAILED, lambda q: saf._flex_or_none("dsa", "DSA", flex, q, q, q, q)


def _deepseek_v4(monkeypatch, flex):
    monkeypatch.setattr(dv4, "deepseek_v4_flex_attention", lambda module, q, *args: flex(q))
    return dv4._FAILED, lambda q: dv4._flex_or_none(None, q, q, None, 1.0)


def _sparse_gqa(monkeypatch, flex):
    monkeypatch.setattr(sa, "_flex_eligible", lambda q, kv_len = None: True)
    monkeypatch.setattr(sa, "_flex_kernel_options", lambda q: None)
    monkeypatch.setattr(sa, "_FLEX", lambda q, k, v, **kwargs: flex(q))
    monkeypatch.delenv("UNSLOTH_SPARSE_ATTN_BACKEND", raising = False)

    def attend(q):
        topk = torch.arange(4).expand(q.shape[0], q.shape[2], 4).contiguous()
        return sa.sparse_gqa_attn(q, q, q, topk, 0.25).transpose(1, 2)
    return sa._FAILED, attend


class _Layer(torch.nn.Module):
    def __init__(self, attend):
        super().__init__()
        self.proj, self.attend = torch.nn.Linear(16, 16), attend

    def forward(self, hidden_states):
        q = self.proj(hidden_states).unflatten(-1, (2, 8)).transpose(1, 2)
        out = self.attend(q)
        out = q if out is None else out
        return hidden_states + out.transpose(1, 2).flatten(2)


class _Model(torch.nn.Module):
    def __init__(self, attend):
        super().__init__()
        self.layers = torch.nn.ModuleList(_Layer(attend) for _ in range(LAYERS))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


@pytest.mark.parametrize("handler", [_dsa, _deepseek_v4, _sparse_gqa])
def test_every_layer_keeps_flex_after_a_refused_compile(monkeypatch, handler):
    from torch._dynamo.testing import CompileCounter

    compiled = torch.compile(lambda q: q * 2.0, backend = CompileCounter(), dynamic = False)
    ran, asked = [], []

    def flex(q):
        out = compiled(q)
        ran.append(q.shape[2])
        return out

    failed, attend = handler(monkeypatch, flex)
    before = dict(failed)
    failed.clear()
    torch.manual_seed(0)
    model = _Model(lambda q: asked.append(q.shape[2]) or attend(q)).train()

    def step(n):
        loss = model(torch.ones(1, n, 16, requires_grad = True)).square().mean()
        loss.backward()
        return loss.detach()

    torch._dynamo.reset()
    try:
        step(32)
        calls = [lambda: step(64)] * 2
        result, why = lm.run_layer_major(model.layers, calls, model = model)
        assert result is None and why.startswith(lm.COMPILED_IN_WINDOW), why
        assert not failed
        assert all(p.grad is not None for p in model.parameters())
        model.zero_grad(set_to_none = True)
        for call in calls:
            call()
        grads = [p.grad.clone() for p in model.parameters()]
        ran.clear()
        asked.clear()
        model.zero_grad(set_to_none = True)
        result, why = lm.run_layer_major(model.layers, calls, model = model)
        assert why is None, why
        assert not failed and len(asked) >= 2 * LAYERS and ran == asked
        assert all(torch.equal(p.grad, g) for p, g in zip(model.parameters(), grads))
    finally:
        torch._dynamo.reset()
        failed.clear()
        failed.update(before)


@pytest.mark.parametrize("handler", [_dsa, _deepseek_v4, _sparse_gqa])
def test_a_real_flex_failure_still_latches(monkeypatch, handler):
    def broken(q):
        raise RuntimeError("no kernel for this shape")

    failed, attend = handler(monkeypatch, broken)
    before = dict(failed)
    failed.clear()
    try:
        attend(torch.ones(1, 2, 32, 8))
        assert len(failed) == 1
    finally:
        failed.clear()
        failed.update(before)
