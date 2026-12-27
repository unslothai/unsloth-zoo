# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import unsloth_zoo.rl_replacements as rr
from unsloth_zoo import rocm_gemm_ktail as kt
from unsloth_zoo.fused_losses import chunked_logprob as cl

ROWS = 150
CHUNK = 100


class _Tokens(TorchDispatchMode):

    def __init__(self, vocab, hidden):
        super().__init__()
        self.head, self.tokens = (vocab, hidden), []

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        name = func.overloadpacket.__name__
        if name in ("mm", "addmm_", "addmm"):
            a, b = args[-2:]
            if b.shape[1] == self.head[1] and b.shape[0] != self.head[0]:
                self.tokens.append(int(b.shape[0]))
        return func(*args, **(kwargs or {}))


@pytest.fixture(params = [True, False], ids = ["padded", "off"])
def padded(request, monkeypatch):
    monkeypatch.setattr(kt, "KTAIL_FORCE", request.param)
    monkeypatch.setattr(kt, "KTAIL_OFF", not request.param)
    return request.param


@pytest.mark.parametrize("a_wide, b_wide, tokens, parts", [
    (20, 128, 100, [64, 64]), (128, 20, 100, [64, 64]), (20, 128, 30, [64]), (20, 128, 64, [64]), (20, 128, 128, [128]), (20, 128, 0, [0]),
    (128, 64, 100, [100]),
])
def test_token_parts(padded, a_wide, b_wide, tokens, parts):
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(a_wide, tokens, generator = g), torch.randn(tokens, b_wide, generator = g)
    got = kt.token_parts(a, b)
    assert [x.shape[1] for x, _ in got] == (parts if padded else [tokens])
    if not padded:
        assert got[0][0] is a and got[0][1] is b
    torch.testing.assert_close(sum(x @ y for x, y in got), a @ b)


@pytest.mark.parametrize("product, shapes", [
    (lambda a, b: sum(x @ y for x, y in kt.token_parts(a, b)), [((20, k), (k, 24)) for k in (100, 128, 150, 192)]),
    (lambda a, b: kt.spare_rows(a).t() @ kt.spare_rows(b), [((50, w), (50, w + 1)) for w in (24, 64, 63, 128)]),
], ids = ["token_parts", "spare_rows"])
def test_no_recompile_without_gfx12(monkeypatch, product, shapes):
    monkeypatch.setattr(kt, "KTAIL_FORCE", False)
    monkeypatch.setattr(kt, "KTAIL_DEVICES", frozenset())
    graphs = []
    torch._dynamo.reset()
    compiled = torch.compile(product, dynamic = True, backend = lambda gm, _: graphs.append(gm) or gm.forward)
    for a, b in shapes:
        a, b = torch.ones(a), torch.ones(b)
        torch.testing.assert_close(compiled(a, b), product(a, b))
    assert len(graphs) == 1


def _logprobs(hidden, head, index):
    return cl.UnslothChunkedLogProbs.apply(hidden, head, None, index, CHUNK, 1.0, 0.0, 0.0, 0.0, False)[0]


def _fused_accumulate(hidden, head, index):
    from unsloth_zoo.fused_losses import fused_linear as fl

    class Head(torch.autograd.Function):
        @staticmethod
        def forward(ctx, weight):
            return weight.new_zeros(ROWS)

        @staticmethod
        def backward(ctx, grad):
            acc = torch.zeros_like(head)
            for start in range(0, ROWS, CHUNK):
                dz = _dz(hidden, head, index)[start:start + CHUNK] * grad[start:start + CHUNK, None]
                fl._dz_t_h(acc, dz, hidden.detach()[start:start + CHUNK])
            return acc
    return Head.apply(head)


def _dz(hidden, head, index):
    z = (hidden.detach() @ head.detach().t()).softmax(-1)
    return torch.nn.functional.one_hot(index, head.shape[0]) - z


def _recompute(hidden, head, index):
    return rr.chunked_hidden_states_selective_log_softmax_recompute(
        hidden[None], head, index[None], chunks = 2, max_rows_per_chunk = CHUNK, fp32_lm_head = False, fp32_lm_head_cuda = False,
        fused_linear = False)[0]


def _kept_set(hidden, head, index):
    return rr.grpo_kept_set_logprobs(
        hidden[None], head, index[None], chunks = 2, max_rows_per_chunk = CHUNK, support_top_k = 0, support_top_p = 1.0)[0]


@pytest.mark.parametrize("vocab, hidden_size, affected", [(37, 24, True), (37, 128, True), (128, 64, False)])
@pytest.mark.parametrize("path", [_logprobs, _fused_accumulate, _recompute, _kept_set], ids = lambda f: f.__name__[1:])
def test_head_gradient(padded, monkeypatch, path, vocab, hidden_size, affected):
    monkeypatch.setattr(rr.chunked_hidden_states_selective_log_softmax_recompute, "_use_compiled", False, raising = False)
    g = torch.Generator().manual_seed(0)
    hidden = torch.randn(ROWS, hidden_size, generator = g)
    head = (torch.randn(vocab, hidden_size, generator = g) * 0.1).requires_grad_()
    index, weights = torch.randint(0, vocab, (ROWS,), generator = g), torch.randn(ROWS, generator = g)
    out = path(hidden, head, index)
    with _Tokens(vocab, hidden_size) as seen:
        (out.reshape(-1) * weights).sum().backward()
    assert seen.tokens
    assert all(t == 64 for t in seen.tokens) == (padded and affected), seen.tokens
    dense = head.detach().double().requires_grad_()
    logps = torch.log_softmax(hidden.double() @ dense.t(), -1).gather(1, index[:, None])[:, 0]
    (logps * weights).sum().backward()
    torch.testing.assert_close(head.grad.double(), dense.grad, rtol = 1e-4, atol = 1e-5)


def _fp32_out(hidden, head, index):
    return torch.log_softmax(cl.fp32_out_linear(hidden, head), -1).gather(1, index[:, None])[:, 0]


def _preference(hidden, head, index):
    from unsloth_zoo.fused_losses.preference_loss import fused_linear_token_logps
    out = fused_linear_token_logps(hidden[None], head, None, index[None], torch.ones(1, ROWS, dtype = torch.bool), chunk_size = CHUNK)
    return out["per_token_logps"].reshape(-1)


def _whole_tile(hidden, head, index):
    from unsloth_zoo.fused_losses import fused_linear as fl

    class Head(torch.autograd.Function):
        @staticmethod
        def forward(ctx, weight):
            return weight.new_zeros(ROWS)

        @staticmethod
        def backward(ctx, grad):
            out = torch.empty_like(head)
            fl._dz_t_h_into(out, (_dz(hidden.float(), head.float(), index) * grad[:, None]).to(head.dtype), hidden.detach())
            return out
    return Head.apply(head)


@pytest.mark.parametrize("vocab, affected", [(200, True), (128, False)])
@pytest.mark.parametrize("path", [_fp32_out, _preference, _whole_tile], ids = lambda f: f.__name__[1:])
def test_half_heads_with_a_float32_gradient(padded, monkeypatch, path, vocab, affected):
    """These products write float32: AMD's kernels for them read past the end just the same."""
    from unsloth_zoo.fused_losses import fused_linear as fl, preference_loss as pl
    behind, real = [], torch.mm

    def spy(product, at):
        def run(*args, **kwargs):
            a, b = args[at:at + 2]
            if b.shape[1] == 64 and b.shape[0] != vocab and a.shape[0] % 64:
                behind.append(a.untyped_storage().nbytes() - (a.storage_offset() + a.numel()) * a.element_size())
            return product(*args, **kwargs)
        return run

    def half(a, b, out_dtype = None, out = None):  # the CPU has no float32 output for 16-bit inputs
        y = real(a.float(), b.float())
        return y if out is None else out.copy_(y)

    monkeypatch.setattr(torch, "mm", spy(half, 0))
    monkeypatch.setattr(pl, "_use_fused_linear", lambda weight: False)
    monkeypatch.setattr(pl, "_mm_float32", spy(lambda a, b: real(a.float(), b.float()), 0))
    monkeypatch.setattr(fl, "_mm_into", spy(fl._mm_into, 1))
    g = torch.Generator().manual_seed(0)
    hidden = torch.randn(ROWS, 64, generator = g).to(torch.bfloat16)
    head = (torch.randn(vocab, 64, generator = g) * 0.1).to(torch.bfloat16).requires_grad_()
    index, weights = torch.randint(0, vocab, (ROWS,), generator = g), torch.randn(ROWS, generator = g)
    out = path(hidden, head, index)
    (out.float().reshape(-1) * weights).sum().backward()
    assert bool(behind) is affected
    if affected:
        assert (min(behind) >= kt._SPARE) is padded, behind
    dense = head.detach().double().requires_grad_()
    logps = torch.log_softmax(hidden.double() @ dense.t(), -1).gather(1, index[:, None])[:, 0]
    (logps * weights).sum().backward()
    torch.testing.assert_close(head.grad.double(), dense.grad, rtol = 0.05, atol = 0.05)
