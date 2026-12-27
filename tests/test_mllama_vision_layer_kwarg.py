# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""`hidden_states=` on transformers 5.x, `hidden_state=` before."""
import pytest
import torch

mllama = pytest.importorskip("transformers.models.mllama.modeling_mllama")

from unsloth_zoo.temporary_patches.misc import patch_MllamaVisionEncoderLayer


def _vision_config():
    from transformers.models.mllama.configuration_mllama import MllamaVisionConfig
    config = MllamaVisionConfig(hidden_size = 16, attention_heads = 2, intermediate_size = 32,
                                num_hidden_layers = 2, num_global_layers = 1, image_size = 28, patch_size = 14,
                                intermediate_layers_indices = [0], vision_output_dim = 32)
    config._attn_implementation = "eager"
    return config


def test_patched_layer_runs_under_the_installed_encoder():
    patch_MllamaVisionEncoderLayer()
    config = _vision_config()
    encoder = mllama.MllamaVisionEncoder(config, num_layers = 2, is_gated = False).eval()
    torch.manual_seed(0)
    hidden = torch.randn(1, 5, 16)
    with torch.no_grad():
        out = encoder(hidden)
    states = out[0] if isinstance(out, (tuple, list)) else getattr(out, "last_hidden_state", out)
    assert states.shape == (1, 5, 16) and torch.isfinite(states).all()


def test_patched_layer_takes_either_argument_name():
    patch_MllamaVisionEncoderLayer()
    layer = mllama.MllamaVisionEncoderLayer(_vision_config(), is_gated = True).eval()
    x = torch.randn(1, 5, 16)
    with torch.no_grad():
        a = layer(hidden_state = x)
        b = layer(hidden_states = x)
        c = layer(x)
    assert torch.equal(a, b) and torch.equal(a, c)
