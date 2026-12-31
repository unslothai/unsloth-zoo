# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Gate and up of two GGUF types share one stack, the narrower rows padded: each half is a view with gaps."""

import types

import pytest
import torch

from unsloth_zoo.gguf_kernels import GGML_BLOCK, GGMLType as T
from unsloth_zoo.gguf_kernels import ops
from unsloth_zoo.gguf_kernels.testing import random_packed


def _half(kind, E, N, K, other, second):
    """(one half as a view into the stack, the same bytes without gaps)"""
    row = lambda t: K // GGML_BLOCK[t][0] * GGML_BLOCK[t][1]
    p = random_packed(kind, E * N, K, seed = 5, special = False).view(E, N, row(kind))
    stack = torch.zeros(E, 2 * N, max(row(kind), row(other)), dtype = torch.uint8)
    view = stack[:, N * second : N * (second + 1), : row(kind)]
    view.copy_(p)
    return view, p


COUNTS = torch.tensor([3, 0, 5, 1], dtype = torch.int32)


def _rows(K):
    return torch.randn(9, K, generator = torch.Generator().manual_seed(0)).bfloat16()


@pytest.mark.parametrize("addend", [False, True])
@pytest.mark.parametrize("second", [0, 1])
@pytest.mark.parametrize("kind, other", [(T.IQ1_S, T.IQ2_XS), (T.IQ2_XXS, T.IQ2_S), (T.IQ2_S, T.IQ2_XXS)])
def test_a_view_gives_the_product_of_its_copy(kind, other, second, addend):
    shape = (4, 32, 256)
    view, p = _half(kind, *shape, other, second)
    out = []
    for packed in (view, p):
        if addend:
            with torch.no_grad(), ops.grouped_addend(torch.ones(9, 32, dtype = torch.bfloat16)) as box:
                out.append((ops.gguf_grouped_mm(_rows(256), packed, kind, shape, COUNTS),))
            assert box.used
            continue
        x = _rows(256).requires_grad_()
        y = ops.gguf_grouped_mm(x, packed, kind, shape, COUNTS)
        y.sum().backward()
        out.append((y, x.grad))
    assert all(torch.equal(a, b) for a, b in zip(*out))


def test_only_a_kernel_that_reads_gaps_gets_the_view(monkeypatch):
    seen = []
    few = types.SimpleNamespace(grouped_rows = lambda x, packed, *a: seen.append(packed) or False)
    monkeypatch.setattr(ops, "_few_rows", lambda *a: few)
    view, _ = _half(T.IQ1_S, 4, 32, 2048, T.IQ2_XS, 1)
    narrow, _ = _half(T.IQ1_S, 4, 32, 256, T.IQ2_XS, 1)
    assert view.stride(1) == 592 and narrow.stride(1) == 74
    ops.gguf_grouped_mm(_rows(2048), view, T.IQ1_S, (4, 32, 2048), COUNTS)
    few.READS_STRIDES = True
    ops.gguf_grouped_mm(_rows(2048), view, T.IQ1_S, (4, 32, 2048), COUNTS)
    ops.gguf_grouped_mm(_rows(256), narrow, T.IQ1_S, (4, 32, 256), COUNTS)   # rows not 16 bytes apart
    old, new, unaligned = seen
    assert old.is_contiguous() and unaligned.is_contiguous()
    assert new.data_ptr() == view.data_ptr() and new.stride() == view.stride()


def test_backward_keeps_no_copy():
    view, _ = _half(T.IQ1_S, 4, 32, 256, T.IQ2_XS, 1)
    kept = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: kept.append(t) or t, lambda t: t):
        ops.gguf_grouped_mm(_rows(256).requires_grad_(), view, T.IQ1_S, (4, 32, 256), COUNTS)
    assert any(t.data_ptr() == view.data_ptr() for t in kept if t.dtype == torch.uint8)
    assert all(t.data_ptr() == view.data_ptr() for t in kept if t.dtype == torch.uint8)
