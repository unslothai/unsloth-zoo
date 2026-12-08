# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""The training reserve the offload planners keep free sizes activations by the residual stream width: Qwen4 /
DeepSeek-V4.1 / GLM-5.3-Flash layers take hidden_size * streams wide inputs (4x on Qwen4-35B-A3B)."""

import types

import pytest

from unsloth_zoo.block_swap import estimate_training_reserve_bytes, residual_streams


def _cfg(model_type, **kw):
    return types.SimpleNamespace(model_type = model_type, hidden_size = 2048, vocab_size = 1000, **kw)


@pytest.mark.parametrize(
    "config, streams",
    [
        (_cfg("qwen4_moe_text", hc_count = 4), 4),
        (_cfg("qwen4_exp_text", hc_count = 4), 4),
        (_cfg("deepseek_v41", hc_mult = 4), 4),
        (_cfg("glm5_next_text", hc_mult = 4, hc_eps = 1e-6), 4),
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
