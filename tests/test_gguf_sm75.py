# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
import torch

from unsloth_zoo.gguf_kernels import GGML_BLOCK, GGMLType as T, dequantize_reference
from unsloth_zoo.gguf_kernels import ops
from unsloth_zoo.gguf_kernels.testing import random_packed
from unsloth_zoo.temporary_patches import moe_grouped_sm75 as sm


KINDS = list(ops._SM75_ROWS_PER_EXPERT)


@pytest.fixture
def fresh(monkeypatch):
    monkeypatch.setattr(ops, "_SM75_CHECKED", set(), raising = False)
    monkeypatch.setattr(ops, "_SM75_FAILED", set(), raising = False)
    monkeypatch.delenv("UNSLOTH_GGUF_SM75", raising = False)
    monkeypatch.delenv("UNSLOTH_GGUF_PRE_SM80_FUSED", raising = False)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("trans", [True, False])
def test_one_launch_instead_of_a_dense_chunk(fresh, monkeypatch, kind, trans):
    monkeypatch.setattr(ops, "_fused_ok", lambda *a: True)
    monkeypatch.setattr(ops, "_tensor_core_dot", lambda index: False)
    monkeypatch.setattr(sm, "sm75_on", lambda index: True)
    ops._SM75_CHECKED.add((None, kind, trans))
    seen = []
    def launch(index, key, source, name, grid, threads, args):
        seen.append(key)
        assert name == "sm75_gemm" and "#define GGUF_BYTES " in source()
        assert args[3].tolist() == [2 * (i + 1) for i in range(64)]
        assert args[9] * 2 * 64 == args[1].numel()
        args[2].zero_()
        return True
    monkeypatch.setattr(sm, "_launch", launch)
    counts = torch.full((64,), 2, dtype = torch.int32)
    x = torch.ones(128, 256 if trans else 64, dtype = torch.float16)
    p = torch.zeros(64, 64, GGML_BLOCK[kind][1], dtype = torch.uint8)
    y = ops._grouped_impl(x, p, kind, (64, 64, 256), counts, trans)
    assert seen == [("gguf", GGML_BLOCK[kind][1], trans)]
    # The experts' own LoRA takes the same launch and is added to the product, as after a decode.
    lora = torch.randn(y.shape, generator = torch.Generator().manual_seed(0)).half()
    joined = ops._grouped_impl(x, p, kind, (64, 64, 256), counts, trans, lora)
    assert len(seen) == 2 and torch.equal(joined, y + lora)
    monkeypatch.setenv("UNSLOTH_GGUF_SM75", "0")
    assert torch.equal(y, ops._grouped_impl(x, p, kind, (64, 64, 256), counts, trans))
    assert torch.equal(joined, ops._grouped_impl(x, p, kind, (64, 64, 256), counts, trans, lora))
    assert len(seen) == 2


@pytest.mark.parametrize("kind", KINDS)
def test_sm75_packed_forward_and_input_gradient(fresh, kind):
    if not torch.cuda.is_available() or not sm.sm75_on(0):
        pytest.skip("needs a tensor-core Turing GPU")
    shape = (64, 264, 512)
    counts = [0, 3, 64, 129] + [1] * 60
    p = random_packed(kind, 64 * 264, 512, seed = 5, special = False).cuda(0)
    x = (torch.randn(sum(counts), 512, device = p.device) * 0.01).half().requires_grad_()
    y = ops.gguf_grouped_mm(x, p, kind, shape, torch.tensor(counts, device = p.device))
    dy = torch.randn_like(y).mul_(0.01)
    dx, = torch.autograd.grad(y, x, dy)
    w = dequantize_reference(p.cpu(), kind, shape, torch.float16).float()
    for result, arg, weights, trans in ((y, x, w.mT, True), (dx, dy, w, False)):
        assert (0, kind, trans) in ops._SM75_CHECKED and not ops._SM75_FAILED
        ref = torch.cat([rows @ we for rows, we in zip(arg.detach().cpu().float().split(counts), weights)])
        assert (result.detach().cpu().float() - ref).abs().max() <= 0.002 * ref.abs().max()
    lora = torch.randn_like(y).mul_(0.01)
    with torch.no_grad(), ops.grouped_addend(lora) as box:
        joined = ops.gguf_grouped_mm(x, p, kind, shape, torch.tensor(counts, device = p.device))
    assert box.used and torch.equal(joined, y.detach() + lora)


@pytest.mark.parametrize("kind, rows", [(T.Q3_K, 2), (T.IQ3_S, 65), (T.IQ1_S, 65)])
def test_sm75_skips_other_formats_and_large_iq_products(fresh, monkeypatch, kind, rows):
    monkeypatch.setattr(ops, "_fused_ok", lambda *a: True)
    monkeypatch.setattr(ops, "_tensor_core_dot", lambda index: False)
    monkeypatch.setattr(ops, "_sm75_packed", lambda *a: pytest.fail("unexpected packed product"))
    p = torch.zeros(64, 64, GGML_BLOCK[kind][1], dtype = torch.uint8)
    counts = torch.full((64,), rows, dtype = torch.int32)
    x = torch.ones(64 * rows, 256, dtype = torch.float16)
    assert not ops._grouped_impl(x, p, kind, (64, 64, 256), counts, True).any()
