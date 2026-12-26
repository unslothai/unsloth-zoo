# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

# torch 2.10's dynamic create_block_mask miscounted blocks for one-block lengths.
from __future__ import annotations

import pytest
import torch

NAMES = ("kv_num_blocks", "q_num_blocks", "full_kv_num_blocks", "full_q_num_blocks")


def _utils():
    from unsloth_zoo.flex_attention import utils
    if not utils.HAS_FLEX_ATTENTION:
        pytest.skip("no flex attention")
    return utils


def test_one_block_lengths_build_eagerly(monkeypatch):
    utils = _utils()
    monkeypatch.setattr(utils, "_ONE_BLOCK_MISCOMPILE", True, raising = False)
    BS = utils.FLEX_ATTENTION_BLOCK_SIZE
    assert not utils._compile_block_mask(4, 64, BS, BS)
    assert not utils._compile_block_mask(None, None, 1, 4096)
    assert utils._compile_block_mask(4, 64, BS + 1, BS + 1)
    assert utils._compile_block_mask(64, 64, 1, 1 << 20)
    assert utils._compile_block_mask(8, 64, 1, 32768)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "flex attention block masks need CUDA")
def test_compiled_block_mask_matches_eager_after_going_dynamic():
    utils = _utils()
    from torch.nn.attention.flex_attention import create_block_mask as eager_create_block_mask
    torch._dynamo.reset()

    def causal(b, h, q, kv):
        return q >= kv

    # Two long lengths make the builder dynamic before the short ones.
    for L in (512, 700, 100, 64, 128, 129, 300):
        got = utils.compiled_create_block_mask(causal, 4, 64, L, L, device = "cuda")
        ref = eager_create_block_mask(causal, 4, 64, L, L, device = "cuda")
        for name in NAMES:
            a, b = getattr(got, name), getattr(ref, name)
            if a is None and b is None:
                continue
            assert torch.equal(a, b), f"L={L} {name}: {a.flatten()[:4].tolist()} vs {b.flatten()[:4].tolist()}"


def test_fixed_torch_keeps_the_compiled_builder(monkeypatch):
    utils = _utils()
    monkeypatch.setattr(utils, "_ONE_BLOCK_MISCOMPILE", False, raising = False)
    BS = utils.FLEX_ATTENTION_BLOCK_SIZE
    assert utils._compile_block_mask(4, 64, BS, BS)
    assert utils._compile_block_mask(None, None, 1, 4096)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "flex attention block masks need CUDA")
def test_block_mask_inside_an_outer_compile_matches_eager():
    utils = _utils()
    from torch.nn.attention.flex_attention import create_block_mask as eager_create_block_mask
    torch._dynamo.reset()

    def causal(b, h, q, kv):
        return q >= kv

    def outer(x):
        m = utils.compiled_create_block_mask(causal, 4, 64, x.shape[0], x.shape[0], device = "cuda")
        return tuple(getattr(m, name) for name in NAMES)

    compiled = torch.compile(outer)
    try:
        for L in (512, 700, 100, 64, 128, 129, 300):
            got = compiled(torch.empty(L, device = "cuda"))
            ref = eager_create_block_mask(causal, 4, 64, L, L, device = "cuda")
            for name, a in zip(NAMES, got):
                b = getattr(ref, name)
                if a is None and b is None:
                    continue
                assert torch.equal(a, b), f"L={L} {name}: {a.flatten()[:4].tolist()} vs {b.flatten()[:4].tolist()}"
    finally:
        torch._dynamo.reset()
