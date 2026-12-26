# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")


def test_symbool_is_causal_compiles_fullgraph(monkeypatch):
    import unsloth_zoo.temporary_patches.misc as misc
    import transformers.integrations.sdpa_attention as sdpa_module
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    # CI's UNSLOTH_COMPILE_DISABLE=1 skips the patch, so install it here.
    monkeypatch.delenv("UNSLOTH_COMPILE_DISABLE", raising = False)
    monkeypatch.setattr(sdpa_module, "sdpa_attention_forward", sdpa_module.sdpa_attention_forward)
    monkeypatch.setitem(ALL_ATTENTION_FUNCTIONS, "sdpa", ALL_ATTENTION_FUNCTIONS["sdpa"])
    misc.patch_sdpa_bool_causal_mask()

    forward = sdpa_module.sdpa_attention_forward
    assert getattr(forward, "__unsloth_bool_causal_mask_fix__", False)

    class Layer(torch.nn.Module):
        is_causal = True

    layer = Layer()

    def attend(q):
        is_causal = layer.is_causal and q.shape[2] > 1
        return forward(layer, q, q, q, None, scaling = 0.125, is_causal = is_causal)[0]

    torch._dynamo.reset()
    compiled = torch.compile(attend, fullgraph = True, dynamic = True, backend = "eager")
    for length in (5, 7, 1):
        q = torch.randn(1, 2, length, 16)
        torch.testing.assert_close(compiled(q), attend(q))
