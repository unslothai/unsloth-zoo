# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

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
    monkeypatch.setattr(layer, "crop", getattr(layer.crop, "__wrapped__", layer.crop))
    sliding_cache.patch_sliding_cache_storage()
    return original


def _model(seed = 0):
    torch.manual_seed(seed)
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
    layer = cache_utils.DynamicSlidingWindowLayer(sliding_window = WINDOW)
    states = torch.randn(1, 1, 100, 4)
    patched(layer, states, states.clone())
    assert min(_bytes(layer)) > 2


def test_one_token_copies_nothing(patched, monkeypatch):
    layer = cache_utils.DynamicSlidingWindowLayer(sliding_window = WINDOW)
    layer.update(torch.randn(1, 1, 100, 4), torch.randn(1, 1, 100, 4))
    monkeypatch.setattr(sliding_cache, "_holds_too_much", lambda t: pytest.fail("looked at a single token"))
    layer.update(torch.randn(1, 1, 1, 4), torch.randn(1, 1, 1, 4))


needs_past_recording = pytest.mark.skipif(
    not hasattr(cache_utils.DynamicSlidingWindowLayer, "activate_past_recording"),
    reason = "assisted decoding uses no sliding window cache before past recording",
)


@needs_past_recording
@pytest.mark.parametrize("remove", (0, 3))
def test_crop_after_a_recorded_prompt_owns_only_its_window(patched, remove):
    layer = cache_utils.DynamicSlidingWindowLayer(sliding_window = WINDOW)
    layer.activate_past_recording()
    states = torch.randn(1, 1, 100, 4)
    layer.update(states, states.clone())
    layer.crop(-remove)
    end = 100 - remove
    want = states[:, :, end - WINDOW + 1 : end]
    assert torch.equal(layer.keys, want) and torch.equal(layer.values, want)
    assert max(_bytes(layer)) <= 2, _bytes(layer)


@needs_past_recording
def test_assisted_decoding_drops_the_prompt_and_keeps_the_answer(patched, monkeypatch):
    held, layer_type = [], cache_utils.DynamicSlidingWindowLayer
    crop = layer_type.crop

    def spy(self, *args, **kwargs):
        out = crop(self, *args, **kwargs)
        held.append(max(_bytes(self)))
        return out

    monkeypatch.setattr(layer_type, "crop", spy)
    model, assistant = _model(), _model(seed = 1)
    ids = torch.randint(3, 64, (1, 100), generator = torch.Generator().manual_seed(1))
    kwargs = dict(max_new_tokens = 12, do_sample = False, pad_token_id = 0, eos_token_id = None)
    got = model.generate(ids, assistant_model = assistant, **kwargs)
    assert held and max(held) <= 2, held
    assert torch.equal(got, model.generate(ids, **kwargs))
