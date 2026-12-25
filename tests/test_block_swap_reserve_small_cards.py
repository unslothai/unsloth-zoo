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
"""The training reserve offload_layers = "auto" plans with: 2048 rows of logits, or, where that refuses the load, the
logits the fused loss really builds plus a margin. No GPU needed."""

import os
import sys
import types

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from unsloth_zoo import block_swap
from unsloth_zoo.block_swap import estimate_training_reserve_bytes, remember_small_logits, training_step_bytes
from unsloth_zoo.fused_losses import chunked_logprob, cross_entropy_loss, fused_linear

GiB = 2**30
GEMMA3_4B = types.SimpleNamespace(hidden_size = 2560, vocab_size = 262208, num_attention_heads = 8, head_dim = 256)
MARGIN = 512 << 20
WIDE = dict(safety_bytes = 0, fragmentation = 0, flash_attention = False)
BARE = dict(WIDE, small_logits = True)


@pytest.fixture(autouse = True)
def _sixteen_bit(monkeypatch):
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "0")
    monkeypatch.delenv("WORLD_SIZE", raising = False)
    monkeypatch.setattr(block_swap, "_SMALL_LOGITS_LOADS", set())


@pytest.mark.parametrize("batch", [1, 2, 4, 8, 32])
def test_the_small_charge_is_only_for_a_load_that_needed_it(batch):
    full = max(2048 * 262208 * 4, batch * 2048 * 2560 * 48)
    assert estimate_training_reserve_bytes(GEMMA3_4B, 2048, batch, **WIDE) == full
    remember_small_logits(GEMMA3_4B, True)
    small = estimate_training_reserve_bytes(GEMMA3_4B, 2048, batch, **WIDE)
    assert small == estimate_training_reserve_bytes(GEMMA3_4B, 2048, batch, **BARE) <= full
    remember_small_logits(GEMMA3_4B, False)
    assert estimate_training_reserve_bytes(GEMMA3_4B, 2048, batch, **WIDE) == full


def test_logits_are_charged_at_the_chunk_the_fused_loss_builds(monkeypatch):
    monkeypatch.setattr(fused_linear, "_budget_bytes", lambda device: 2 * GiB)
    rows = fused_linear.fused_linear_rows(2048, 2560, 262208)
    assert rows <= 512
    got = estimate_training_reserve_bytes(GEMMA3_4B, 2048, **BARE)
    acts = 2 * 2048 * 2560 * 48
    assert got == max(rows * 262208 * 4, acts) + MARGIN + acts // 4
    assert got == estimate_training_reserve_bytes(GEMMA3_4B, 2048, 2, **BARE)
    assert got < 1.2 * GiB


# Memory the allocator reserved over the loaded weights in Gemma-3-4B QLoRA steps (rank 16, 2048 tokens, RTX 3090): batch
# 1 measured with a 4-bit base, 2 and 4 from runs with an int8 base, less what int8 added at batch 1.
@pytest.mark.parametrize("batch, reserved", [(1, 0.99), (2, 1.41), (4, 2.14)])
def test_the_reserve_keeps_a_margin_over_the_measured_step(batch, reserved):
    lora = 29_802_496 * 10  # rank 16 on every language linear: weight, gradient, 8-bit Adam state
    got = estimate_training_reserve_bytes(
        GEMMA3_4B, 2048, batch, extra_bytes = lora, flash_attention = True, small_logits = True)
    assert got > (reserved + 0.4) * GiB


@pytest.mark.parametrize("module, name, value", [
    (chunked_logprob, "_FUSED_LINEAR", False), (cross_entropy_loss, "N_CHUNKS", "1"),
    (cross_entropy_loss, "TARGET_GB", "4"), (cross_entropy_loss, "_CHUNKED_CE", False),
])
def test_a_loss_without_chunks_keeps_the_old_charge(monkeypatch, module, name, value):
    monkeypatch.setattr(module, name, value)
    assert estimate_training_reserve_bytes(GEMMA3_4B, 2048, **BARE) == 2048 * 262208 * 4


def test_a_ddp_rank_keeps_the_old_charge(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    assert estimate_training_reserve_bytes(GEMMA3_4B, 2048, **BARE) == 2048 * 262208 * 4


def test_float32_training_doubles_the_activations_under_the_old_charge(monkeypatch):
    acts = 3 * 2048 * 2560 * 48
    assert estimate_training_reserve_bytes(GEMMA3_4B, 2048, 3, **BARE) == acts + MARGIN + acts // 4
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "1")
    old = estimate_training_reserve_bytes(GEMMA3_4B, 2048, 3, **WIDE)
    assert estimate_training_reserve_bytes(GEMMA3_4B, 2048, 3, **BARE) == min(old, 2 * acts + MARGIN + acts // 2)


def _plan(free, layer = None, max_host_bytes = None):
    transformers = pytest.importorskip("transformers")
    import torch
    from unsloth_zoo.device_map_planner import plan_block_swap
    config = transformers.LlamaConfig(
        hidden_size = 256, intermediate_size = 512, num_hidden_layers = 4, num_attention_heads = 4,
        num_key_value_heads = 4, vocab_size = 262208, tie_word_embeddings = True,
    )
    with torch.device("meta"):
        model = transformers.LlamaForCausalLM(config)
        if layer is not None:
            for block in model.model.layers:
                layer(block)
    return config, plan_block_swap(model = model, max_memory = {0: free}, seq_len = 2048, max_host_bytes = max_host_bytes)


def test_auto_plans_a_large_vocabulary_model_that_fits():
    config, plan = _plan(2 * GiB)
    assert plan.layers == 0 and "batches of 2 x 2048 tokens" in plan.describe()
    # The trainer's estimates follow the load, else it would refuse the batch the load made room for.
    assert plan.reserve_bytes < 2 * GiB < estimate_training_reserve_bytes(config, 2048, 2, small_logits = False)
    assert estimate_training_reserve_bytes(config, 2048, 2) < 2 * GiB


def test_a_load_that_fits_with_the_full_charge_keeps_it():
    _plan(2 * GiB)
    config, plan = _plan(4 * GiB)
    assert plan.reserve_bytes > 2 * GiB and "batches of" not in plan.describe()
    assert not block_swap._SMALL_LOGITS_LOADS


def test_a_load_that_fits_neither_way_names_the_smaller_charge():
    from unsloth_zoo.device_map_planner import DeviceMapInfeasible
    with pytest.raises(DeviceMapInfeasible, match = r"batches of 2 x 2048 tokens"):
        _plan(GiB)
    assert not block_swap._SMALL_LOGITS_LOADS


@pytest.mark.parametrize("quantizer, counted, missing", [
    ("Bnb4BitHfQuantizer", 64 * 16 // 2, 64 * 16 * 3 // 2), ("Bnb4BitHfQuantizer", 64 * 16 * 2, 0),
    ("FineGrainedFP8HfQuantizer", 64 * 16 // 2, 0),
])
def test_the_16_bit_token_table_is_counted_in_full(quantizer, counted, missing):
    import torch
    from unsloth_zoo.device_map_planner import _uncounted_embedding_bytes
    model = torch.nn.Module()
    model.embed = torch.nn.Embedding(64, 16, dtype = torch.bfloat16, device = "meta")
    model.get_input_embeddings = lambda: model.embed
    assert _uncounted_embedding_bytes(model, type(quantizer, (), {})(), {"embed": counted}) == missing


def test_fused_expert_stacks_keep_the_full_charge():
    import torch
    from unsloth_zoo.device_map_planner import DeviceMapInfeasible

    def experts(block):
        block.mlp.stack = torch.nn.Parameter(torch.empty(4, 256, 8))
    with pytest.raises(DeviceMapInfeasible):
        _plan(2 * GiB, experts)


def test_a_moe_keeps_the_old_charge():
    for experts in (dict(num_local_experts = 32), dict(moe_num_experts = [64, 64])):
        moe = types.SimpleNamespace(hidden_size = 2560, vocab_size = 262208, **experts)
        assert estimate_training_reserve_bytes(moe, 2048, **BARE) == 2048 * 262208 * 4


def _shape(kind, hidden, mlp, heads, head_dim, vocab):
    return types.SimpleNamespace(model_type = kind, hidden_size = hidden, intermediate_size = mlp, vocab_size = vocab,
                                 num_attention_heads = heads, head_dim = head_dim)


GEMMA3 = {
    "1B": _shape("gemma3_text", 1152, 6912, 4, 256, 262144),
    "4B": _shape("gemma3_text", 2560, 10240, 8, 256, 262208),
    "12B": _shape("gemma3_text", 3840, 15360, 16, 256, 262208),
}
QWEN3_8B = _shape("qwen3", 4096, 12288, 32, 128, 151936)


# Memory a QLoRA step (rank 16, 2048 tokens, 8-bit Adam) took besides the weights, in GiB: Gemma-3 on RTX 4090, Qwen3-8B
# on L4 (flash attention backward) and T4.
@pytest.mark.parametrize("config, batch, lora, flash, measured", [
    (GEMMA3["1B"], 4, 13.0e6, True, 1.06),
    (GEMMA3["4B"], 1, 29.8e6, True, 0.62), (GEMMA3["4B"], 2, 29.8e6, True, 1.06), (GEMMA3["4B"], 4, 29.8e6, True, 1.94),
    (GEMMA3["12B"], 2, 65.5e6, True, 1.78), (GEMMA3["12B"], 4, 65.5e6, True, 3.07),
    (QWEN3_8B, 16, 43.6e6, True, 8.30), (QWEN3_8B, 24, 43.6e6, True, 12.77), (QWEN3_8B, 16, 43.6e6, False, 6.36),
])
def test_a_known_batch_is_charged_what_its_step_took(config, batch, lora, flash, measured):
    extra = int(lora) * 6  # gradient and 8-bit Adam state: the weights are on the card already
    need = training_step_bytes(config, 2048, batch, extra, flash_attention = flash)
    assert measured * 0.995 * GiB < need < (measured * 1.1 + 0.2) * GiB
    kept = estimate_training_reserve_bytes(config, 2048, batch, extra_bytes = extra, flash_attention = flash,
                                           known_batch = True)
    assert kept == need + (256 << 20)


def test_a_known_batch_follows_the_step_not_the_loader_margins(monkeypatch):
    kw = dict(flash_attention = False, known_batch = True)
    assert estimate_training_reserve_bytes(GEMMA3["4B"], 2048, 8, **kw) > 1.7 * estimate_training_reserve_bytes(
        GEMMA3["4B"], 2048, 4, **kw)
    moe = types.SimpleNamespace(hidden_size = 2560, vocab_size = 262208, num_local_experts = 32, model_type = "gpt_oss")
    assert estimate_training_reserve_bytes(moe, 2048, 1, **kw) > training_step_bytes(
        moe, 2048, 1, flash_attention = False) + GiB
    half = training_step_bytes(QWEN3_8B, 2048, 8, flash_attention = True)
    monkeypatch.setenv("UNSLOTH_FORCE_FLOAT32", "1")
    assert training_step_bytes(QWEN3_8B, 2048, 8, flash_attention = True) > 1.9 * half
