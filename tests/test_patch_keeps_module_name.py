# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""exec'd import patches must not import dunders such as `__name__`."""

import os

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")


def test_merge_quantization_patch_keeps_misc_module_name():
    import unsloth_zoo.temporary_patches.misc as misc

    misc.patch_merge_quantization_configs()
    assert misc.__dict__["__name__"] == "unsloth_zoo.temporary_patches.misc"
    for name in ("__file__", "__spec__", "__loader__", "__package__"):
        value = misc.__dict__.get(name)
        assert value is None or "quantizers" not in str(getattr(value, "name", value)), name


def test_sdpa_wrapper_compiles_fullgraph():
    import unsloth_zoo.temporary_patches.misc as misc

    misc.patch_merge_quantization_configs()
    misc.patch_sdpa_bool_causal_mask()
    import transformers.integrations.sdpa_attention as sdpa_module

    forward = sdpa_module.sdpa_attention_forward
    assert forward.__module__ != "transformers.quantizers.auto"

    class Layer(torch.nn.Module):
        is_causal = True

    layer = Layer()
    torch._dynamo.reset()
    compiled = torch.compile(lambda q, k, m: forward(layer, q, k, k, m, scaling = 0.125)[0], fullgraph = True, backend = "eager")
    q = torch.randn(1, 2, 1, 64)
    k = torch.randn(1, 2, 16, 64)
    mask = torch.ones(1, 1, 1, 16, dtype = torch.bool)
    out = compiled(q, k, mask)
    torch.testing.assert_close(out, forward(layer, q, k, k, mask, scaling = 0.125)[0])
