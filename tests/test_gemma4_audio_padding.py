# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""A clip gives the same audio tokens alone and padded next to a longer clip, with every attention implementation."""

import pytest
import torch

gemma4 = pytest.importorskip("transformers.models.gemma4.modeling_gemma4")
if not hasattr(gemma4, "Gemma4AudioModel"):
    pytest.skip("this transformers has no Gemma 4 audio encoder", allow_module_level = True)

FRAMES = (123, 389)


def _encoder(implementation):
    from transformers.models.gemma4.configuration_gemma4 import Gemma4AudioConfig
    from unsloth_zoo.temporary_patches.gemma4 import patch_Gemma4AudioModel_eager_mask

    patch_Gemma4AudioModel_eager_mask()
    config = Gemma4AudioConfig(hidden_size = 64, num_hidden_layers = 2, num_attention_heads = 4, output_proj_dims = 32,
                               subsampling_conv_channels = [128, 32])
    config._attn_implementation = implementation
    torch.manual_seed(0)
    return gemma4.Gemma4AudioModel(config).eval()


def _tokens(encoder, clips):
    longest = max(len(c) for c in clips)
    features = torch.stack([torch.nn.functional.pad(c, (0, 0, 0, longest - len(c))) for c in clips])
    mask = torch.arange(longest)[None] < torch.tensor([len(c) for c in clips])[:, None]
    out = encoder(features, mask)
    return [x[m.bool()] for x, m in zip(out.last_hidden_state, out.attention_mask)]


@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
def test_padding_does_not_change_a_clip(implementation):
    if implementation == "sdpa" and not gemma4.Gemma4AudioModel._supports_sdpa:
        pytest.skip("this transformers has only eager attention here")
    clips = [torch.randn(n, 128, generator = torch.Generator().manual_seed(n)) for n in FRAMES]
    encoder = _encoder(implementation)
    with torch.no_grad():
        together = _tokens(encoder, clips)
        for clip, got in zip(clips, together):
            torch.testing.assert_close(got, _tokens(encoder, [clip])[0], rtol = 1e-3, atol = 1e-4)


def test_eager_gives_the_tokens_of_sdpa():
    if not gemma4.Gemma4AudioModel._supports_sdpa:
        pytest.skip("this transformers has only eager attention here")
    clips = [torch.randn(n, 128, generator = torch.Generator().manual_seed(n)) for n in FRAMES]
    with torch.no_grad():
        for eager, sdpa in zip(_tokens(_encoder("eager"), clips), _tokens(_encoder("sdpa"), clips)):
            torch.testing.assert_close(eager, sdpa, rtol = 1e-3, atol = 1e-4)
