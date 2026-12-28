# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

# torch 2.10's dynamic create_block_mask miscounted blocks for one-block lengths.
from __future__ import annotations

import importlib.util
import inspect
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

NAMES = ("kv_num_blocks", "q_num_blocks", "full_kv_num_blocks", "full_q_num_blocks")
LONG_THEN_SHORT = (512, 700, 100, 64, 128, 129, 300)
FAKE_CUDA_MEMORY = 8 << 30


def _utils_on_a_fake_cuda_device(utils):
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: SimpleNamespace(total_memory = FAKE_CUDA_MEMORY))
        spec = importlib.util.spec_from_file_location(utils.__name__, utils.__file__)
        fresh = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(fresh)
    return fresh


def _utils():
    from unsloth_zoo.flex_attention import utils
    if not utils.HAS_FLEX_ATTENTION and not torch.cuda.is_available():
        utils = _utils_on_a_fake_cuda_device(utils)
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


def test_compiled_builder_inside_fullgraph(monkeypatch):
    utils = _utils()
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    monkeypatch.setattr(utils, "_ONE_BLOCK_MISCOMPILE", False)
    from torch.nn.attention.flex_attention import create_block_mask

    def causal(b, h, q, k):
        return q >= k

    def build(x):
        n = x.shape[0]
        m = utils.compiled_create_block_mask(causal, None, None, n, n, device = x.device)
        return m.kv_num_blocks, m.q_num_blocks

    compiled = torch.compile(build, backend = "eager", dynamic = True, fullgraph = True)
    try:
        for n in (300, 64):
            ref = create_block_mask(causal, None, None, n, n, device = "cpu")
            torch.testing.assert_close(compiled(torch.empty(n)), (ref.kv_num_blocks, ref.q_num_blocks))
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("dtype", [torch.bool, torch.int8, torch.int32])
def test_single_column_matches_torch(dtype):
    from unsloth_zoo.flex_attention.utils import _single_column

    flags = torch.tensor([[0, 1], [1, 0]], dtype = dtype).t().unsqueeze(-1)
    counts, indices = _single_column(flags)
    assert counts.is_contiguous() and indices.is_contiguous()
    assert counts.dtype == indices.dtype == torch.int32
    assert torch.equal(counts, flags.sum(-1))
    assert torch.equal(indices, flags.int().argsort(-1, descending = True))


def test_patch_only_touches_known_signature_once():
    from unsloth_zoo.flex_attention.utils import _patch_block_counts

    changed = SimpleNamespace(_dense_to_ordered = lambda dense_mask, other: None)
    assert not _patch_block_counts(changed)
    assert not _patch_block_counts(SimpleNamespace())

    def original(dense_mask):
        return dense_mask

    flex = SimpleNamespace(_dense_to_ordered = original)
    assert _patch_block_counts(flex)
    wrapped = flex._dense_to_ordered
    assert _patch_block_counts(flex) and flex._dense_to_ordered is wrapped
    assert wrapped.__wrapped__ is original
    x = torch.ones(2, 1)
    assert wrapped(x) is x


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "flex attention block masks need CUDA")
def test_compiled_block_mask_matches_eager_after_going_dynamic():
    utils = _utils()
    from torch.nn.attention.flex_attention import create_block_mask as eager_create_block_mask
    torch._dynamo.reset()

    def causal(b, h, q, kv):
        return q >= kv

    for L in LONG_THEN_SHORT:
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


@pytest.mark.skipif(not torch.__version__.startswith(("2.6.", "2.7.", "2.8.", "2.9.")), reason = "legacy Dynamo")
def test_offset_mask_inside_fullgraph():
    import torch.nn.attention.flex_attention as flex
    import transformers.generation.utils as generation
    from transformers import masking_utils
    from unsloth_zoo.temporary_patches.misc import patch_transformers_masks

    def build(x):
        mod = masking_utils.add_offsets_to_mask_function(masking_utils.causal_mask_function, 1, 0)
        mask = flex.create_block_mask(mod, 2, None, x.shape[0], x.shape[0], device = x.device)
        return tuple(getattr(mask, name) for name in NAMES)

    with patch.dict(vars(masking_utils)), patch.dict(vars(generation)), \
         patch.object(flex, "_get_mod_type", flex._get_mod_type), patch.object(flex.BlockMask, "to", flex.BlockMask.to):
        patch_transformers_masks()
        compiled = torch.compile(build, backend = "eager", dynamic = True, fullgraph = True)
        try:
            for n in (300, 64):
                x = torch.empty(n)
                torch.testing.assert_close(compiled(x), build(x))
        finally:
            torch._dynamo.reset()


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
        for L in LONG_THEN_SHORT:
            got = compiled(torch.empty(L, device = "cuda"))
            ref = eager_create_block_mask(causal, 4, 64, L, L, device = "cuda")
            for name, a in zip(NAMES, got):
                b = getattr(ref, name)
                if a is None and b is None:
                    continue
                assert torch.equal(a, b), f"L={L} {name}: {a.flatten()[:4].tolist()} vs {b.flatten()[:4].tolist()}"
    finally:
        torch._dynamo.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "requires CUDA Inductor")
@pytest.mark.parametrize("block_size", [64, 128, 256, (128, 64)])
def test_fullgraph_mask_after_long_batch(block_size):
    from torch.nn.attention.flex_attention import create_block_mask
    _utils()
    metadata = NAMES + tuple(n.replace("num_blocks", "indices") for n in NAMES)

    def causal(b, h, q, k):
        return q >= k

    def build(q, k):
        m = create_block_mask(causal, 2, None, q.shape[0], k.shape[0], "cuda", block_size)
        return tuple(getattr(m, name) for name in metadata)

    torch._dynamo.reset()
    try:
        compiled = torch.compile(build, dynamic = True, fullgraph = True)
        for q, k in [(512, 512), (700, 700), (100, 100), (64, 64), (128, 128), (64, 512), (512, 64), (300, 300)]:
            args = torch.empty(q, device = "cuda"), torch.empty(k, device = "cuda")
            for got, expected in zip(compiled(*args), build(*args)):
                torch.testing.assert_close(got, expected, rtol = 0, atol = 0)
    finally:
        torch._dynamo.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "requires CUDA Inductor")
def test_transformers_mask_after_long_batch():
    from torch.nn.attention.flex_attention import create_block_mask
    from transformers import masking_utils

    _utils()
    build = masking_utils.flex_attention_mask
    old = "cache_position" in inspect.signature(build).parameters
    torch._dynamo.reset()
    try:
        for length in LONG_THEN_SHORT:
            kwargs = {"cache_position": torch.arange(length, device = "cuda")} if old else {
                "q_length": length, "device": "cuda",
            }
            got = build(batch_size = 2, kv_length = length, **kwargs)
            ref = create_block_mask(got.mask_mod, 2, None, length, length, device = "cuda")
            for name in NAMES:
                torch.testing.assert_close(getattr(got, name), getattr(ref, name))
    finally:
        torch._dynamo.reset()


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "requires CUDA Inductor")
def test_short_sparse_gqa():
    from unsloth_zoo.flex_attention.sparse_blocks import _flex
    from torch.nn.attention.flex_attention import create_block_mask

    def causal(b, h, q, k):
        return q >= k

    # Triton 3.3.1 fails even plain FP16 Flex on Turing ("Unsupported conversion from f16 to f16").
    turing_27 = torch.__version__.startswith("2.7.") and torch.cuda.get_device_capability() == (7, 5)
    dtype = torch.float32 if turing_27 else torch.float16
    q, k, v = [torch.randn(1, h, 32, 64, device = "cuda", dtype = dtype, requires_grad = True)
               for h in (4, 1, 1)]
    mask = create_block_mask(causal, 1, 1, 32, 32, device = "cuda")
    got = _flex(q, k, v, mask, 0.125)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float(), v.float(), is_causal = True, enable_gqa = True,
    )
    dy = torch.randn_like(got)
    actual = torch.autograd.grad(got, (q, k, v), dy)
    expected = torch.autograd.grad(ref, (q, k, v), dy.float())
    for a, b in zip((got, *actual), (ref, *expected)):
        assert (a.float() - b.float()).norm() < 0.005 * b.float().norm()


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "requires CUDA Inductor")
def test_sparse_tiles_after_long_batch():
    from unsloth_zoo.flex_attention.sparse_blocks import tile_block_mask

    def causal(b, h, q, k):
        return q >= k

    def build(x):
        n = x.shape[0]
        rows = torch.arange((n + 127) // 128, device = x.device)
        tiles = (rows[:, None] >= rows[None, :])[None, None].expand(2, 1, -1, -1)
        mask = tile_block_mask(tiles, torch.zeros_like(tiles), causal, n, n)
        return tuple(getattr(mask, name) for name in NAMES)

    torch._dynamo.reset()
    try:
        compiled = torch.compile(build, dynamic = True, fullgraph = True)
        for n in LONG_THEN_SHORT:
            x = torch.empty(n, device = "cuda")
            torch.testing.assert_close(compiled(x), build(x))
    finally:
        torch._dynamo.reset()
