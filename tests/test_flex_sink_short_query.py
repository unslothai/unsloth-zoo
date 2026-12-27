# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import types

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "flex attention compiles for CUDA here")


def _attn(heads_q, heads_kv):
    from unsloth_zoo.flex_attention import HAS_FLEX_ATTENTION

    if not HAS_FLEX_ATTENTION:
        pytest.skip("no flex attention in this torch")
    self_attn = torch.nn.Module()
    self_attn.sinks = torch.nn.Parameter(torch.randn(heads_q, device = "cuda"))
    self_attn.num_key_value_groups = heads_q // heads_kv
    self_attn.scaling = 0.125
    self_attn.sliding_window = None
    self_attn.train()
    return self_attn


@pytest.mark.parametrize("q_len", [70, 100])
def test_short_query_sink_attention_compiles(q_len, request):
    from unsloth_zoo.flex_attention import flex_attention_with_sink

    torch._dynamo.reset()
    # config.patch, not monkeypatch: pytest 9.2's undo deletes unseen ConfigModule keys.
    strict = torch._dynamo.config.patch(suppress_errors = False)
    strict.__enter__()
    request.addfinalizer(lambda: strict.__exit__(None, None, None))
    gen = torch.Generator(device = "cuda").manual_seed(0)
    self_attn = _attn(4, 2)
    q = torch.randn(1, 4, q_len, 64, device = "cuda", dtype = torch.bfloat16, generator = gen)
    k = torch.randn(1, 2, q_len, 64, device = "cuda", dtype = torch.bfloat16, generator = gen)
    v = torch.randn(1, 2, q_len, 64, device = "cuda", dtype = torch.bfloat16, generator = gen)
    with torch.no_grad():
        got = flex_attention_with_sink(self_attn, q, k, v)
        want = flex_attention_with_sink(self_attn, q, k, v, compile = False)
    torch.testing.assert_close(got.float(), want.float(), atol = 2e-2, rtol = 2e-2)
