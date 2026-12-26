# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import contextlib

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from unsloth_zoo.cpu.ops import cpu_chunked_log_probs

V, H, N = 512, 32, 40
METRICS = ("log_sum_sq_probs", "mean_logits", "is_top1")


class _VocabGemms(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args = (), kwargs = None):
        if func in (torch.ops.aten.mm.default, torch.ops.aten.addmm.default):
            if any(isinstance(x, torch.Tensor) and V in tuple(x.shape) for x in args):
                self.count += 1
        return func(*args, **(kwargs or {}))


def _run(monkeypatch, one_pass, outputs, autocast, softcap, use_bias, count = False):
    monkeypatch.setenv("UNSLOTH_CPU_CE_CHUNK_ELEMENTS", str(16 * V))
    monkeypatch.setenv("UNSLOTH_CPU_HEAD_ONE_PASS", "1" if one_pass else "0")
    g = torch.Generator().manual_seed(0)
    weight = torch.randn(V, H, generator = g).requires_grad_()
    bias = torch.randn(V, generator = g).requires_grad_() if use_bias else None
    hidden = torch.randn(N, H, generator = g).requires_grad_()
    targets = torch.randint(0, V, (N,), generator = g)
    counter = _VocabGemms()
    ctx = torch.autocast("cpu", dtype = torch.bfloat16) if autocast else contextlib.nullcontext()
    with ctx, (counter if count else contextlib.nullcontext()):
        out = cpu_chunked_log_probs(hidden, weight, bias, targets, 0.7, None, softcap, 1.0, outputs)
        out[0].sum().backward()
    grads = (hidden.grad, weight.grad, bias.grad if use_bias else None)
    return out, grads, counter.count


@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("softcap, use_bias", [(None, False), (30.0, True)])
@pytest.mark.parametrize("outputs", [METRICS, ("mean_logits",), ("entropy", "mean_logits", "is_top1")])
def test_metrics_in_one_pass_match_two_pass(monkeypatch, autocast, softcap, use_bias, outputs):
    head, head_grads, _ = _run(monkeypatch, True, outputs, autocast, softcap, use_bias)
    base, base_grads, _ = _run(monkeypatch, False, outputs, autocast, softcap, use_bias)
    for a, b in zip(head, base):
        assert (a is None) == (b is None)
        if a is not None:
            assert torch.equal(a, b)
    for name, value in zip(("log_probs", "entropy", *METRICS), head):
        if name in METRICS and name in outputs:
            assert not value.requires_grad
    for a, b in zip(head_grads, base_grads):
        assert (a is None) == (b is None)
        if a is not None:
            assert torch.equal(a, b)


def test_metrics_add_no_vocab_gemm(monkeypatch):
    _, _, plain = _run(monkeypatch, True, (), False, None, False, count = True)
    _, _, with_metrics = _run(monkeypatch, True, METRICS, False, None, False, count = True)
    _, _, two_pass = _run(monkeypatch, False, METRICS, False, None, False, count = True)
    # 3 chunks x (forward, recompute, 2 grad GEMMs) = 12; the kill switch adds one GEMM per chunk (+3).
    assert plain == 12
    assert with_metrics == plain
    assert two_pass == plain + 3
