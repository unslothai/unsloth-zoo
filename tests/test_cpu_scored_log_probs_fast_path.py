# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import pytest
import torch

from unsloth_zoo.cpu import ops


@pytest.mark.parametrize("training", [True, False])
def test_bf16_head_limits_fp32_scratch_without_shrinking_projection(monkeypatch, training):
    vocab, width, n = 32768, 8, 145
    gen = torch.Generator().manual_seed(42)
    h = torch.randn(n, width, generator = gen).bfloat16().requires_grad_(training)
    w = torch.randn(vocab, width, generator = gen).bfloat16()
    bias = torch.randn(vocab, generator = gen).bfloat16()
    targets = torch.randint(0, vocab, (n,), generator = gen)
    outputs = ("mean_logits", "is_top1") + (("entropy", "log_sum_sq_probs") if training else ())
    buffers, projections = [], []
    allocate, mm = ops._chunk_buffers, torch.mm

    def record_buffers(*args):
        scratch, low = allocate(*args)
        buffers.append((scratch.numel(), low.shape[0]))
        return scratch, low

    def record_mm(a, b, **kwargs):
        if b.shape == (width, vocab):
            projections.append(a.shape[0])
        return mm(a, b, **kwargs)

    def score(enabled):
        monkeypatch.setenv("UNSLOTH_CPU_TILE_HEAD_STATS", enabled)
        result = ops.cpu_chunked_log_probs(h, w, bias, targets, 0.7, None, 20.0, 0.196, outputs, rows = 139)
        grad = torch.autograd.grad(result[0].sum(), h)[0] if training else None
        return (*result, grad)

    score("0")  # On torch 2.6 the first call of a process can round differently from every later one.
    monkeypatch.setattr(ops, "_chunk_buffers", record_buffers)
    monkeypatch.setattr(torch, "mm", record_mm)
    reference = score("0")
    tiled = score("1")
    assert projections == [139, 6, 139, 6]
    assert buffers == [(139 * vocab, 139), (128 * vocab, 139)]
    for a, b in zip(tiled, reference):
        if b is None:
            assert a is None
        else:
            # The CPU's vectorized elementary functions can round the final partial vector differently.
            tol = 4 * torch.finfo(torch.float32).eps if a.dtype == torch.float32 else 0
            torch.testing.assert_close(a, b, rtol = tol, atol = tol)


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_compiled_scoring_of_several_chunks_matches_eager(dtype, training):
    gen = torch.Generator().manual_seed(0)
    h, w = (torch.randn(rows, 8, generator = gen).to(dtype) for rows in (100, 5003))
    targets = torch.randint(0, 5003, (100,), generator = gen)
    outputs = ("mean_logits", "is_top1") + (("entropy",) if training else ())

    def score(h):
        return ops.cpu_chunked_log_probs(h, w, None, targets, 0.7, None, 20.0, 0.5, outputs, rows = 32)

    def run(function):
        x = h.clone().requires_grad_(training)
        result = [value for value in function(x) if value is not None]
        return result + ([torch.autograd.grad(result[0].sum(), x)[0]] if training else [])

    for a, b in zip(run(torch.compile(score, backend = "aot_eager")), run(score)):
        assert torch.equal(a, b)


def _reference(hidden, weight, bias, targets, temperature, softcap, scale, dtype):
    # Same rounding of the logits to the head dtype, then float64.
    logits = (hidden.to(dtype) @ weight.to(dtype).t()).double()
    if bias is not None:
        logits = logits + bias.to(dtype).double()
    logits = logits * scale
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    logits = logits / temperature
    log_probs = torch.log_softmax(logits, -1).gather(-1, targets[:, None]).squeeze(-1)
    return log_probs, logits.mean(-1), logits.argmax(-1) == targets


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bias, softcap, scale, temperature", [
    (False, None, 1.0, 1.0), (True, 30.0, 0.5, 0.7), (False, None, 1.0, 0.9),
])
def test_no_grad_scoring_matches_reference(dtype, bias, softcap, scale, temperature, monkeypatch):
    torch.manual_seed(0)
    n, hdim, vocab = 37, 16, 300
    hidden = torch.randn(n, hdim)
    weight = torch.randn(vocab, hdim) * 0.5
    b = torch.randn(vocab) if bias else None
    if bias:
        b[5] = float("-inf")
    targets = torch.randint(0, vocab, (n,))
    targets[0] = 5 if bias else targets[0]
    calls = []
    original = ops._scored_log_probs
    monkeypatch.setattr(ops, "_scored_log_probs", lambda *a: calls.append(1) or original(*a))
    monkeypatch.setenv("UNSLOTH_CPU_CE_CHUNK_ELEMENTS", str(8 * vocab))
    with torch.no_grad():
        lp, ent, sq, mean, top1 = ops.cpu_chunked_log_probs(
            hidden.to(dtype), weight.to(dtype), b.to(dtype) if bias else None, targets, temperature, None,
            final_logit_softcapping = softcap, logit_scale = scale, outputs = ("mean_logits", "is_top1"))
    assert calls, "no-grad scoring did not take the fast path"
    assert ent is None and sq is None and lp.dtype == torch.float32
    ref_lp, ref_mean, ref_top1 = _reference(hidden, weight, b, targets, temperature, softcap, scale, dtype)
    finite = torch.isfinite(ref_lp)
    assert torch.equal(finite, torch.isfinite(lp))
    torch.testing.assert_close(lp[finite].double(), ref_lp[finite], atol = 2e-5, rtol = 1e-5)
    torch.testing.assert_close(mean.double(), ref_mean, atol = 2e-5, rtol = 1e-5)
    assert torch.equal(top1, ref_top1)
    grad_lp = ops.cpu_chunked_log_probs(
        hidden.to(dtype).requires_grad_(), weight.to(dtype), b.to(dtype) if bias else None, targets, temperature, None,
        final_logit_softcapping = softcap, logit_scale = scale, outputs = ())[0].detach()
    torch.testing.assert_close(lp[finite], grad_lp[finite], atol = 2e-5, rtol = 1e-5)


@pytest.mark.parametrize("hidden_grad", [False, True])
def test_frozen_head_chunk_floor(monkeypatch, hidden_grad):
    monkeypatch.delenv("UNSLOTH_CPU_CE_CHUNK_ELEMENTS", raising = False)
    vocab = 16 * 1024 * 1024 // 64 + 1  # trainable-head budget gives only 63 rows
    hidden, weight = torch.randn(400, 4), torch.randn(vocab, 4)
    rows = []
    real_mm = torch.mm

    def counting_mm(a, b, *args, **kwargs):
        rows.append(a.shape[0])
        return real_mm(a, b, *args, **kwargs)

    monkeypatch.setattr(torch, "mm", counting_mm)
    hidden.requires_grad_(hidden_grad)
    with torch.set_grad_enabled(hidden_grad):
        ops.cpu_chunked_log_probs(hidden, weight, None, torch.zeros(400, dtype = torch.long), 1.0, None, outputs = ())
    assert rows and rows[0] == min(400, max(ops._SCORE_MIN_ROWS, ops._SCORE_CHUNK_ELEMENTS // vocab)) > 63


def test_entropy_or_grad_keeps_the_gradient_path(monkeypatch):
    monkeypatch.setattr(ops, "_scored_log_probs", lambda *a: pytest.fail("fast path taken"))
    hidden, weight, targets = torch.randn(5, 8), torch.randn(20, 8), torch.randint(0, 20, (5,))
    with torch.no_grad():
        ops.cpu_chunked_log_probs(hidden, weight, None, targets, 1.0, None, outputs = ("entropy",))
    lp = ops.cpu_chunked_log_probs(hidden.requires_grad_(), weight, None, targets, 1.0, None, outputs = ())[0]
    lp.sum().backward()
    assert hidden.grad is not None


@pytest.mark.parametrize("vocab", [64, 32768])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_no_grad_scoring_keeps_confident_log_probs(dtype, vocab):
    # Confident targets: fp32 z_t - logsumexp can round log p_t to 0.
    torch.manual_seed(0)
    n = 16
    targets = torch.randint(0, vocab, (n,))
    targets[: n // 2] = 0
    hidden = torch.randn(n, vocab) * 0.5
    hidden[torch.arange(n), targets] += torch.linspace(5.0, 30.0, n)
    weight = torch.eye(vocab)
    hidden, weight = hidden.to(dtype), weight.to(dtype)
    with torch.no_grad():
        lp = ops.cpu_chunked_log_probs(hidden, weight, None, targets, 1.0, None, outputs = ())[0]
    ref = torch.log_softmax((hidden @ weight.t()).double(), -1).gather(-1, targets[:, None]).squeeze(-1)
    assert (ref < 0).all() and (ref > -1e-7).any()
    assert (lp < 0).all()
    torch.testing.assert_close(lp.double(), ref, atol = 0, rtol = 1e-4)
    grad_lp = ops.cpu_chunked_log_probs(hidden.clone().requires_grad_(), weight, None, targets, 1.0, None,
                                        outputs = ())[0].detach()
    torch.testing.assert_close(lp, grad_lp, atol = 0, rtol = 1e-4)


def test_no_grad_scoring_single_finite_logit():
    bias = torch.full((6,), float("-inf"))
    bias[2] = 0.0
    with torch.no_grad():
        lp = ops.cpu_chunked_log_probs(torch.randn(3, 4), torch.randn(6, 4), bias, torch.tensor([2, 2, 1]), 1.0,
                                       None, outputs = ())[0]
    assert lp[:2].eq(0).all() and torch.isneginf(lp[2])


def test_no_grad_softcap_scoring_skips_the_slope():
    # The no-grad path never needs d(capped)/d(raw): no [rows, V] slope tensors per chunk.
    shapes = []
    hidden, weight, targets = torch.randn(9, 8), torch.randn(50, 8), torch.randint(0, 50, (9,))
    from torch.utils._python_dispatch import TorchDispatchMode

    class Allocs(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args = (), kwargs = None):
            out = func(*args, **(kwargs or {}))
            if func in (torch.ops.aten.mul.Tensor, torch.ops.aten.rsub.Scalar) and out.dim() == 2:
                shapes.append(tuple(out.shape))
            return out

    with torch.no_grad(), Allocs():
        ops.cpu_chunked_log_probs(hidden, weight, None, targets, 1.0, None, final_logit_softcapping = 30.0,
                                  outputs = ())
    assert not shapes


@pytest.mark.parametrize("native", [False, True])
def test_bf16_head_gradient_avoids_emulated_bf16_gemm(monkeypatch, native):
    from torch.utils._python_dispatch import TorchDispatchMode
    monkeypatch.setattr(ops, "_native_bf16_gemm", lambda: native)
    monkeypatch.setattr(ops, "_FP32_HEAD_BLOCK_ELEMENTS", 7 * 24)
    torch.manual_seed(0)
    n, hdim, vocab = 5, 24, 40
    hidden = torch.randn(n, hdim).bfloat16().requires_grad_()
    weight = torch.randn(vocab, hdim).bfloat16()
    targets = torch.randint(0, vocab, (n,))
    head_mms = []

    class Mms(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args = (), kwargs = None):
            if func in (torch.ops.aten.mm.default, torch.ops.aten.mm.out, torch.ops.aten.addmm.default,
                        torch.ops.aten.addmm_.default, torch.ops.aten.addmm.out):
                a, b = args[-2:] if func not in (torch.ops.aten.mm.default, torch.ops.aten.mm.out) else args[:2]
                if a.shape[-1] != hdim:
                    head_mms.append(b.dtype)
            return func(*args, **(kwargs or {}))

    with Mms():
        lp = ops.cpu_chunked_log_probs(hidden, weight, None, targets, 1.0, None, outputs = ())[0]
    assert head_mms == ([torch.bfloat16] if native else [torch.float32] * 6)
    lp.sum().backward()
    h = hidden.detach().float().requires_grad_()
    ref = torch.log_softmax(h.bfloat16().float() @ weight.float().t(), -1).gather(-1, targets[:, None]).sum()
    ref.backward()
    torch.testing.assert_close(hidden.grad.float(), h.grad, atol = 2e-2, rtol = 2e-2)


def _head_mm_dtypes(hdim):
    from torch.utils._python_dispatch import TorchDispatchMode
    seen = []

    class Mms(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args = (), kwargs = None):
            if func in (torch.ops.aten.mm.default, torch.ops.aten.mm.out, torch.ops.aten.addmm_.default):
                a, b = args[:2] if func is not torch.ops.aten.addmm_.default else args[1:3]
                if a.shape[-1] != hdim:
                    seen.append(b.dtype)
            return func(*args, **(kwargs or {}))
    return Mms(), seen


@pytest.mark.parametrize("native", [False, True])
def test_bf16_sft_ce_hidden_gradient_avoids_emulated_bf16_gemm(monkeypatch, native):
    monkeypatch.setattr(ops, "_native_bf16_gemm", lambda: native)
    monkeypatch.setattr(ops, "_FP32_HEAD_BLOCK_ELEMENTS", 7 * 24)
    torch.manual_seed(0)
    n, hdim, vocab = 5, 24, 40
    hidden, weight = torch.randn(n, hdim).bfloat16(), torch.randn(vocab, hdim).bfloat16()
    labels = torch.randint(0, vocab, (n,))
    labels[1] = -100
    mode, seen = _head_mm_dtypes(hdim)
    with torch.autocast("cpu", dtype = torch.bfloat16), mode:
        total, grad_hidden, _ = ops._chunked_ce_forward_loop(hidden, weight, labels, 2, -100, True, False, False,
                                                            amp_dtype = torch.bfloat16)
    assert seen == ([torch.bfloat16] * 3 if native else [torch.float32] * 6 * 3)
    h = hidden.float().requires_grad_()
    logits = (h.bfloat16().float() @ weight.float().t())
    ref = torch.nn.functional.cross_entropy(logits, labels, ignore_index = -100, reduction = "sum")
    ref.backward()
    torch.testing.assert_close(total, ref.detach(), atol = 1e-3, rtol = 1e-3)
    torch.testing.assert_close(grad_hidden.float(), h.grad, atol = 2e-2, rtol = 2e-2)


def test_fp32_hidden_under_bf16_autocast_avoids_emulated_bf16_gemm(monkeypatch):
    monkeypatch.setattr(ops, "_native_bf16_gemm", lambda: False)
    monkeypatch.setattr(ops, "_FP32_HEAD_BLOCK_ELEMENTS", 7 * 24)
    torch.manual_seed(0)
    n, hdim, vocab = 5, 24, 40
    hidden, weight = torch.randn(n, hdim), torch.randn(vocab, hdim)
    labels = torch.randint(0, vocab, (n,))
    mode, seen = _head_mm_dtypes(hdim)
    with torch.autocast("cpu", dtype = torch.bfloat16), mode:
        _, grad_hidden, _ = ops._chunked_ce_forward_loop(hidden, weight, labels, 2, -100, True, False, False,
                                                        amp_dtype = torch.bfloat16)
    assert seen == [torch.float32] * 6 * 3
    assert grad_hidden.dtype == torch.float32 and torch.equal(grad_hidden, grad_hidden.bfloat16().float())
    h = hidden.requires_grad_()
    with torch.autocast("cpu", dtype = torch.bfloat16):
        logits = h @ weight.t()
    torch.nn.functional.cross_entropy(logits.float(), labels, reduction = "sum").backward()
    torch.testing.assert_close(grad_hidden, h.grad, atol = 2e-2, rtol = 2e-2)


def test_float64_head_gradient_stays_float64(monkeypatch):
    monkeypatch.setattr(ops, "_native_bf16_gemm", lambda: False)
    torch.manual_seed(0)
    hidden = torch.randn(4, 8, dtype = torch.float64).requires_grad_()
    weight = torch.randn(12, 8, dtype = torch.float64)
    targets = torch.randint(0, 12, (4,))
    mode, seen = _head_mm_dtypes(8)
    with mode:
        lp = ops.cpu_chunked_log_probs(hidden, weight, None, targets, 1.0, None, outputs = ())[0]
    assert seen == [torch.float64]

def test_bf16_log_probs_gradient_compiles_fullgraph():
    torch.manual_seed(0)
    hidden = torch.randn(6, 16).bfloat16().requires_grad_()
    weight, targets = torch.randn(32, 16).bfloat16(), torch.randint(0, 32, (6,))
    fn = lambda h: ops.cpu_chunked_log_probs(h, weight, None, targets, 1.0, None, outputs = ())[0]  # noqa: E731
    torch._dynamo.reset()
    out = torch.compile(fn, fullgraph = True, backend = "eager")(hidden)
    out.sum().backward()
    assert hidden.grad is not None and torch.isfinite(hidden.grad.float()).all()
