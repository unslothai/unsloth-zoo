# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


"""transformers 5.x CSM depth decode steps must replay as a CUDA graph (positions on device)."""
import inspect
import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
modeling_csm = pytest.importorskip("transformers.models.csm.modeling_csm")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a CUDA device")


def _depth():
    from transformers import CsmDepthDecoderConfig, StaticCache

    config = CsmDepthDecoderConfig(
        hidden_size = 32, intermediate_size = 64, num_hidden_layers = 2, num_attention_heads = 2,
        num_key_value_heads = 1, head_dim = 16, num_codebooks = 8, vocab_size = 64, backbone_hidden_size = 32,
        max_position_embeddings = 9,
    )
    torch.manual_seed(0)
    model = modeling_csm.CsmDepthDecoderForCausalLM._from_config(config, dtype = torch.float32).cuda().eval()
    return model, StaticCache(config = config, max_cache_len = 9)


def _state(cache):
    return [(t, t.clone()) for layer in cache.layers for t in (layer.keys, layer.values, layer.cumulative_length)]


def _restore(state):
    for live, saved in state:
        live.copy_(saved)


def test_depth_decode_step_replays_at_the_next_position():
    try:
        from unsloth_zoo.temporary_patches.misc import patch_CsmDepthDecoderModel_forward
    except ImportError:
        patch_CsmDepthDecoderModel_forward = None
    if patch_CsmDepthDecoderModel_forward is not None:
        patch_CsmDepthDecoderModel_forward()
    model, cache = _depth()
    if "cache_position" in inspect.signature(modeling_csm.CsmDepthDecoderModel.forward).parameters:
        pytest.skip("transformers 4.x passes cache_position")
    dev = "cuda"
    with torch.no_grad():
        prefill = torch.tensor([[0, 5]], device = dev)
        model(input_ids = prefill, backbone_last_hidden_state = torch.randn(1, 32, device = dev),
              past_key_values = cache, use_cache = True, logits_to_keep = 1)
        token = torch.tensor([[7]], device = dev)
        step = lambda: model(input_ids = token, past_key_values = cache, use_cache = True, logits_to_keep = 1).logits  # noqa: E731

        start = _state(cache)
        eager_1 = step().clone()
        eager_2 = step().clone()
        _restore(start)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            step()
        torch.cuda.current_stream().wait_stream(side)
        _restore(start)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = step()
        _restore(start)
        graph.replay()
        first = out.clone()
        graph.replay()
        torch.cuda.synchronize()
    assert torch.equal(first, eager_1)
    assert torch.equal(out, eager_2)
    assert not torch.equal(eager_1, eager_2)
