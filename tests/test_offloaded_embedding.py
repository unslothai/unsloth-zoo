# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch

from unsloth_zoo.offloaded_embedding import offloaded_embedding

needs_op = pytest.mark.skipif(offloaded_embedding is None, reason = "torch.library.custom_op unavailable")


def _table(V = 1000, H = 32, padding_idx = None):
    torch.manual_seed(0)
    # Frozen: the op has no autograd formula.
    return torch.nn.Embedding(V, H, padding_idx = padding_idx, dtype = torch.bfloat16).requires_grad_(False)


@needs_op
@pytest.mark.parametrize("padding_idx", [None, 3])
def test_rows_match_nn_embedding_on_cpu(padding_idx):
    emb = _table(padding_idx = padding_idx)
    ids = torch.randint(0, 1000, (4, 9))
    ids[0, 0] = 3
    out = offloaded_embedding(ids, emb.weight, padding_idx)
    assert torch.equal(out, emb(ids))
    assert out.device == ids.device and out.dtype == emb.weight.dtype


@needs_op
def test_scale_matches_scaled_word_embedding():
    emb = _table(padding_idx = 0)
    scale = torch.tensor(32 ** 0.5)
    ids = torch.randint(0, 1000, (3, 6))
    out = offloaded_embedding(ids, emb.weight, 0, scale)
    assert torch.equal(out, emb(ids) * scale.to(emb.weight.dtype))


@needs_op
def test_fullgraph_compile_has_no_graph_break():
    from torch._dynamo.utils import counters
    emb = _table()
    scale = torch.tensor(2.0, dtype = torch.bfloat16)

    def f(ids):
        return offloaded_embedding(ids, emb.weight, None) * scale

    torch._dynamo.reset()
    counters.clear()
    ids = torch.randint(0, 1000, (2, 5))
    out = torch.compile(f, fullgraph = True, backend = "aot_eager")(ids)
    assert sum(counters["graph_break"].values()) == 0
    assert torch.equal(out, emb(ids) * scale)


def test_op_registers_wherever_custom_op_exists():
    # torch 2.4 to 2.7 have custom_op without `tags`; registration must not depend on it.
    if getattr(torch.library, "custom_op", None) is not None:
        assert offloaded_embedding is not None


@needs_op
def test_gpt_oss_uses_the_shared_op():
    try:
        from unsloth_zoo.temporary_patches import gpt_oss
    except Exception as exc:
        pytest.skip(f"gpt_oss patches unavailable: {exc}")
    assert gpt_oss._offloaded_embedding is offloaded_embedding


@needs_op
@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")
def test_cpu_table_cuda_ids_under_cuda_graphs():
    emb = _table(V = 50021, H = 64)
    proj = torch.randn(64, 8, device = "cuda", dtype = torch.bfloat16)

    def step(ids):
        return offloaded_embedding(ids, emb.weight, None) @ proj

    compiled = torch.compile(step, fullgraph = True, mode = "reduce-overhead")
    with torch.no_grad():
        for i in range(6):
            ids = torch.randint(0, 50021, (4, 1), device = "cuda", generator = None)
            torch.compiler.cudagraph_mark_step_begin()
            out = compiled(ids).clone()
            torch.testing.assert_close(out, emb(ids.cpu()).cuda() @ proj)
