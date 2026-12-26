# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Sliding window layers keep only their window after a long prompt, and the answers stay the same."""

import pytest
import torch
import transformers

cache_utils = pytest.importorskip("transformers.cache_utils")
if not hasattr(cache_utils, "DynamicSlidingWindowLayer"):
    pytest.skip("this transformers has no sliding window cache layer", allow_module_level = True)

from unsloth_zoo.temporary_patches import sliding_cache

WINDOW = 8


@pytest.fixture
def patched(monkeypatch):
    layer = cache_utils.DynamicSlidingWindowLayer
    original = getattr(layer.update, "__wrapped__", layer.update)
    monkeypatch.setattr(layer, "update", original)
    sliding_cache.patch_sliding_cache_storage()
    return original


def _model():
    torch.manual_seed(0)
    config = transformers.Gemma3TextConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 64, num_hidden_layers = 3, num_attention_heads = 2,
        num_key_value_heads = 1, head_dim = 16, sliding_window = WINDOW, max_position_embeddings = 256,
        layer_types = ["sliding_attention", "sliding_attention", "full_attention"], query_pre_attn_scalar = 16,
    )
    return transformers.Gemma3ForCausalLM(config).float().eval()


def _sliding(cache):
    return [l for l in cache.layers if type(l) is cache_utils.DynamicSlidingWindowLayer]


def _bytes(layer):
    return [t.untyped_storage().nbytes() / (t.numel() * t.element_size()) for t in (layer.keys, layer.values)]


@pytest.mark.parametrize("prompt", (3, WINDOW, 100))
def test_the_cache_owns_only_its_window(patched, prompt):
    model = _model()
    ids = torch.randint(3, 64, (2, prompt + 4), generator = torch.Generator().manual_seed(1))
    with torch.no_grad():
        want = model(input_ids = ids, use_cache = False).logits
        cache = cache_utils.DynamicCache(config = model.config)
        model(input_ids = ids[:, :prompt], past_key_values = cache, use_cache = True)
        assert len(_sliding(cache)) == 2
        for layer in _sliding(cache):
            assert layer.keys.shape[-2] == min(prompt, WINDOW - 1)
            assert max(_bytes(layer)) <= 2, _bytes(layer)
        for step in range(prompt, prompt + 4):
            out = model(input_ids = ids[:, step : step + 1], past_key_values = cache, use_cache = True).logits
            torch.testing.assert_close(out[:, -1], want[:, step], rtol = 1e-4, atol = 1e-4)


def test_transformers_still_needs_the_patch(patched):
    """When this fails, transformers keeps no slice of the prompt any more and the patch can go."""
    layer = cache_utils.DynamicSlidingWindowLayer(sliding_window = WINDOW)
    states = torch.randn(1, 1, 100, 4)
    patched(layer, states, states.clone())
    assert min(_bytes(layer)) > 2


def test_one_token_copies_nothing(patched, monkeypatch):
    layer = cache_utils.DynamicSlidingWindowLayer(sliding_window = WINDOW)
    layer.update(torch.randn(1, 1, 100, 4), torch.randn(1, 1, 100, 4))
    monkeypatch.setattr(sliding_cache, "_holds_too_much", lambda t: pytest.fail("looked at a single token"))
    layer.update(torch.randn(1, 1, 1, 4), torch.randn(1, 1, 1, 4))
