# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import types

import pytest

from unsloth_zoo.block_swap import estimate_training_reserve_bytes, residual_streams, training_step_bytes
from unsloth_zoo.device_map_planner import _STEP_SURELY_TAKES


def _cfg(model_type, **kw):
    return types.SimpleNamespace(model_type = model_type, hidden_size = 2048, vocab_size = 1000, **kw)


@pytest.mark.parametrize(
    "config, streams",
    [
        (_cfg("qwen4_moe_text", hc_count = 4), 4),
        (_cfg("qwen4_exp_text", hc_count = 4), 4),
        (_cfg("deepseek_v41", hc_mult = 4), 4),
        (_cfg("glm5_next_text", hc_mult = 4, hc_eps = 1e-6), 4),
        (_cfg("nemochonk", num_residual_streams = 3), 3),
        (_cfg("nemochonk", num_residual_streams = 1), 1),
        (_cfg("new_family", hc_mult = 2, hc_sinkhorn_iters = 20), 2),
        (_cfg("llama"), 1),
        (_cfg("other", hc_count = 4), 1),            # a lone count without hyper-connection fields
        (_cfg("qwen4_moe_text", hc_count = True), 1),
    ],
)
def test_residual_streams(config, streams):
    assert residual_streams(config) == streams


def test_reserve_activations_scale_with_streams():
    seq = 16384
    one = estimate_training_reserve_bytes(_cfg("llama"), seq, logit_rows = 0, safety_bytes = 0, fragmentation = 0,
        flash_attention = False)
    four = estimate_training_reserve_bytes(
        _cfg("qwen4_moe_text", hc_count = 4), seq, logit_rows = 0, safety_bytes = 0, fragmentation = 0,
        flash_attention = False,
    )
    assert one == seq * 2048 * 48
    assert four == 4 * one


@pytest.mark.parametrize("seq_len, batch, measured", [(2048, 1, 0.76), (4096, 1, 1.47), (4096, 2, 2.92)])
def test_nemochonk_reserve_covers_a_measured_step(seq_len, batch, measured):
    """LoRA on 16-bit NemoChonk layers of real width, RTX 3090, every layer recomputed: GiB above the weights."""
    config = types.SimpleNamespace(
        model_type = "nemochonk", hidden_size = 3072, intermediate_size = 12288, vocab_size = 262144,
        num_attention_heads = 16, head_dim = 256, n_routed_experts = 512, num_residual_streams = 3)
    for estimate in (training_step_bytes, estimate_training_reserve_bytes):
        assert estimate(config, seq_len, batch, flash_attention = True) >= measured * 2**30
    # A batch is refused below this share of the step estimate, so one that fits must stay above it.
    assert _STEP_SURELY_TAKES * training_step_bytes(config, seq_len, batch, flash_attention = True) < measured * 2**30
