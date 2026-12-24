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

"""offload_layers = "auto" on a small card: the step reserve is an estimate, so only a step that surely does not fit is
refused. Qwen4-35B-A3B's shape (4 residual streams, 40 layers of 0.45 GiB) on an 8 GB card, meta device, no weights."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from unsloth_zoo import block_swap as bs, device_map_planner as dmp
from unsloth_zoo.device_map_planner import DeviceMapInfeasible, plan_block_swap

GiB = 1 << 30
LAYERS, HIDDEN, VOCAB = 40, 2048, 248320
# HEAD_BYTES: every resident weight outside the layers.
LAYER_BYTES, EMBED_BYTES, HEAD_BYTES = int(0.4456 * GiB), int(0.95 * GiB), int(1.3 * GiB)


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.ModuleList([nn.Linear(HIDDEN, HIDDEN, bias = False) for _ in range(8)])
        self.experts = nn.Module()
        self.experts.gate_up_proj = nn.Parameter(torch.empty(256, 1024, HIDDEN, dtype = torch.bfloat16))
        self.experts.down_proj = nn.Parameter(torch.empty(256, HIDDEN, 512, dtype = torch.bfloat16))


class _Model(nn.Module):
    _no_split_modules = ["_Layer"]

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(model_type = "qwen4_moe_text", hidden_size = HIDDEN, vocab_size = VOCAB, hc_count = 4,
                                      intermediate_size = 8192, num_attention_heads = 16, head_dim = 256,
                                      num_hidden_layers = LAYERS, num_experts = 256, tie_word_embeddings = False)
        self.embed_tokens = nn.Embedding(VOCAB, HIDDEN, dtype = torch.bfloat16)
        self.layers = nn.ModuleList([_Layer() for _ in range(LAYERS)])
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias = False, dtype = torch.bfloat16)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head


@pytest.fixture
def plan(monkeypatch):
    sizes = {f"layers.{i}": LAYER_BYTES for i in range(LAYERS)}
    sizes.update({"layers": LAYERS * LAYER_BYTES, "embed_tokens": EMBED_BYTES, "lm_head": HEAD_BYTES})
    sizes[""] = LAYERS * LAYER_BYTES + EMBED_BYTES + HEAD_BYTES
    monkeypatch.setattr(dmp, "_compute_module_sizes", lambda model, hf_quantizer = None: sizes)
    monkeypatch.setattr(bs, "_flash_attention_backward", lambda device = None: True)
    monkeypatch.setattr(bs, "_linear_attention_bytes", lambda text, seq_len, batch_size = 1: (GiB, GiB // 4))
    monkeypatch.delenv("UNSLOTH_OFFLOAD_AUTO_TIGHT", raising = False)
    with torch.device("meta"):
        model = _Model()

    def run(free_gib, seq_len, **kwargs):
        return plan_block_swap(model = model, max_memory = {0: int(free_gib * GiB)}, seq_len = seq_len,
                               offload_embedding = True, placement = "spread", prefetch_depth = 1, **kwargs)

    return run


def test_an_8_gb_card_trains_8192_tokens(plan):
    p = plan(7.5, 8192)
    assert p.layers == LAYERS - 1 and p.offload_embedding
    left = 7.5 * GiB - (LAYER_BYTES + HEAD_BYTES) - 2 * LAYER_BYTES
    assert p.reserve_bytes == pytest.approx(left, rel = 1e-3), "the plan says what really stays free"
    assert "lower max_seq_length" in p.describe()


def test_a_step_that_surely_does_not_fit_is_still_refused(plan):
    for free, seq_len in ((5.5, 8192), (7.5, 32768)):
        with pytest.raises(DeviceMapInfeasible, match = "Even with 39 of 40 decoder layers"):
            plan(free, seq_len)


def test_switch_host_cap_and_own_reserve_keep_the_refusal(plan, monkeypatch):
    with pytest.raises(DeviceMapInfeasible):
        plan(7.5, 8192, max_host_bytes = 8 * GiB)
    with pytest.raises(DeviceMapInfeasible):
        plan(7.5, 8192, reserve_bytes = 6 * GiB)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_AUTO_TIGHT", "0")
    with pytest.raises(DeviceMapInfeasible):
        plan(7.5, 8192)


def test_a_plan_that_fit_before_is_unchanged(plan):
    p = plan(12, 8192)
    assert 0 < p.layers < LAYERS - 1 and "may take up to" not in p.describe()


def test_the_step_estimate_covers_the_measured_growth():
    # Qwen4-35B-A3B on an L4, 480 steps of 6,998 to 7,814 tokens: 365,344 bytes of peak memory per token.
    text = SimpleNamespace(model_type = "qwen4_moe_text", hidden_size = HIDDEN, hc_count = 4, intermediate_size = 8192,
                           num_attention_heads = 16, head_dim = 256)
    per_token = bs._known_batch_activations(text, 7400, HIDDEN, True, 7400) / 7400
    assert 1.0 < per_token / 365344 < 1.35
    # Longer rows and models with one stream keep their estimate.
    assert bs._known_batch_activations(text, 32768, HIDDEN, False, 32768) == 32768 * 4 * (10 * 8192 + 18 * HIDDEN)
    plain = SimpleNamespace(model_type = "qwen3", hidden_size = HIDDEN, intermediate_size = 8192)
    assert bs._known_batch_activations(plain, 1000, HIDDEN, False, 1000) == 1000 * (10 * 8192 + 18 * HIDDEN)
