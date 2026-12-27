# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""The streaming Nemotron ASR encoder gives the same output with eager and sdpa attention."""

import pytest
import torch

modeling = pytest.importorskip("transformers.models.nemotron_asr_streaming.modeling_nemotron_asr_streaming")

FRAMES = (120, 400)


def _encode(implementation, clips):
    from transformers.models.nemotron_asr_streaming.configuration_nemotron_asr_streaming import (
        NemotronAsrStreamingEncoderConfig,
    )
    from unsloth_zoo.temporary_patches.nemotron_asr import patch_NemotronAsrStreamingEncoder_eager_mask

    patch_NemotronAsrStreamingEncoder_eager_mask()
    config = NemotronAsrStreamingEncoderConfig(hidden_size = 64, num_hidden_layers = 2, num_attention_heads = 4,
                                               intermediate_size = 128, subsampling_conv_channels = 32)
    config._attn_implementation = implementation
    torch.manual_seed(0)
    encoder = modeling.NemotronAsrStreamingEncoder(config).eval()
    longest = max(len(c) for c in clips)
    features = torch.stack([torch.nn.functional.pad(c, (0, 0, 0, longest - len(c))) for c in clips])
    mask = torch.arange(longest)[None] < torch.tensor([len(c) for c in clips])[:, None]
    with torch.no_grad():
        out = encoder(features, attention_mask = mask)
    return [x[m.bool()] for x, m in zip(out.last_hidden_state, out.attention_mask)]


@pytest.mark.parametrize("together", [True, False])
def test_eager_gives_the_output_of_sdpa(together):
    clips = [torch.randn(n, 80, generator = torch.Generator().manual_seed(n)) for n in FRAMES]
    for batch in [clips] if together else [[c] for c in clips]:
        for eager, sdpa in zip(_encode("eager", batch), _encode("sdpa", batch)):
            assert sdpa.isfinite().all()
            torch.testing.assert_close(eager, sdpa, rtol = 1e-3, atol = 1e-4)
