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
"""The training reserve offload_layers = "auto" plans with: the logits the fused loss really builds, plus a margin.
No GPU needed."""

import os
import sys
import types

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from unsloth_zoo.block_swap import estimate_training_reserve_bytes
from unsloth_zoo.fused_losses import chunked_logprob, fused_linear

GiB = 2**30
GEMMA3_4B = types.SimpleNamespace(hidden_size = 2560, vocab_size = 262208, num_attention_heads = 8, head_dim = 256)
MARGIN = 512 << 20
BARE = dict(safety_bytes = 0, fragmentation = 0, flash_attention = False)


@pytest.fixture(autouse = True)
def _sixteen_bit(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "0")
    monkeypatch.delenv("WORLD_SIZE", raising = False)


def test_logits_are_charged_at_the_chunk_the_fused_loss_builds():
    rows = fused_linear.fused_linear_rows(2048, 2560, 262208)
    assert rows <= 512
    got = estimate_training_reserve_bytes(GEMMA3_4B, 2048, **BARE)
    acts = 2 * 2048 * 2560 * 48  # the load plans batch 1 but leaves room for the notebooks' 2 rows
    assert got == max(rows * 262208 * 4, acts) + MARGIN + acts // 4
    assert got == estimate_training_reserve_bytes(GEMMA3_4B, 2048, 2, **BARE)
    # 2048 rows were 2.00 GiB, more than a third of a 6 GB card.
    assert got < 1.2 * GiB


# Memory the allocator reserved over the loaded weights in Gemma-3-4B QLoRA steps (rank 16, 2048 tokens, RTX 3090): batch
# 1 measured with a 4-bit base, 2 and 4 from runs with an int8 base, less what int8 added at batch 1.
@pytest.mark.parametrize("batch, reserved", [(1, 0.99), (2, 1.41), (4, 2.14)])
def test_the_reserve_keeps_a_margin_over_the_measured_step(batch, reserved):
    lora = 29_802_496 * 10  # rank 16 on every language linear: weight, gradient, 8-bit Adam state
    got = estimate_training_reserve_bytes(GEMMA3_4B, 2048, batch, extra_bytes = lora, flash_attention = True)
    assert got > (reserved + 0.4) * GiB


def test_a_loss_without_chunks_keeps_the_old_charge(monkeypatch):
    monkeypatch.setattr(chunked_logprob, "_FUSED_LINEAR", False)
    assert estimate_training_reserve_bytes(GEMMA3_4B, 2048, **BARE) == 2048 * 262208 * 4


def test_a_ddp_rank_keeps_the_old_charge(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert estimate_training_reserve_bytes(GEMMA3_4B, 2048, **BARE) == 2048 * 262208 * 4


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 32])
def test_the_charge_never_rises(batch):
    old = estimate_training_reserve_bytes(GEMMA3_4B, 2048, batch, logit_rows = 2048, **BARE)
    assert estimate_training_reserve_bytes(GEMMA3_4B, 2048, batch, **BARE) <= old


def test_float32_training_doubles_the_activations_under_the_old_charge(monkeypatch):
    acts = 3 * 2048 * 2560 * 48
    assert estimate_training_reserve_bytes(GEMMA3_4B, 2048, 3, **BARE) == acts + MARGIN + acts // 4
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "1")
    old = estimate_training_reserve_bytes(GEMMA3_4B, 2048, 3, logit_rows = 2048, **BARE)
    assert estimate_training_reserve_bytes(GEMMA3_4B, 2048, 3, **BARE) == min(old, 2 * acts + MARGIN + acts // 2)


def test_auto_plans_a_large_vocabulary_model_that_fits():
    """A 262K vocabulary on a small card: the plan used to refuse although one training step fits."""
    transformers = pytest.importorskip("transformers")
    from unsloth_zoo.device_map_planner import plan_block_swap
    config = transformers.LlamaConfig(
        hidden_size = 256, intermediate_size = 512, num_hidden_layers = 4, num_attention_heads = 4,
        num_key_value_heads = 4, vocab_size = 262208, tie_word_embeddings = True,
    )
    import torch
    with torch.device("meta"):
        model = transformers.LlamaForCausalLM(config)
    plan = plan_block_swap(model = model, max_memory = {0: 2 * GiB}, seq_len = 2048)
    assert plan.layers == 0


def test_a_moe_keeps_the_old_charge(monkeypatch):
    # Its decoded 4-bit expert stacks are not counted anywhere else, so the wider logit charge is their room.
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    moe = types.SimpleNamespace(hidden_size = 2560, vocab_size = 262208, num_local_experts = 32)
    assert estimate_training_reserve_bytes(moe, 2048, **BARE) == 2048 * 262208 * 4
