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

"""vLLM max_num_seqs: the KV-gigabyte table ran 32 sequences on an L4 whose cache holds ~49 of 1024 tokens, so a
64-row GRPO generate call decoded in two waves (72 s vs 54 s per step). The KV-sized rule raises the table to the
full-length sequences the estimated cache holds, never past it, and leaves explicit / vision / hybrid models alone."""

import os
import re
import sys
import types
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest

from unsloth_zoo import vllm_utils

GB = 1024 ** 3


def _qwen3_4b(**kw):
    base = dict(
        vocab_size = 151936, hidden_size = 2560, max_position_embeddings = 40960, num_hidden_layers = 36,
        num_attention_heads = 32, num_key_value_heads = 8, head_dim = 128, intermediate_size = 9728,
        tie_word_embeddings = True, model_type = "qwen3", torch_dtype = "bfloat16",
        architectures = ["Qwen3ForCausalLM"],
    )
    base.update(kw)
    return types.SimpleNamespace(**base)


def _table(kv_gb):
    # The load_vllm table rows (KV GB -> max_num_seqs) these cases land in.
    for limit, seqs in ((2, 8), (4, 16), (8, 32), (12, 48), (16, 64), (24, 80), (40, 96), (48, 112), (80, 128)):
        if kv_gb <= limit:
            return seqs
    return 256


def _estimate(config, total_gb, util, max_seq_length):
    total = total_gb * GB
    with patch.object(vllm_utils, "get_mem_info", lambda: (total, total)):
        return vllm_utils.approximate_vllm_memory_usage(
            config, max_seq_length = max_seq_length, gpu_memory_utilization = util,
            enable_lora = True, max_lora_rank = 32,
        )


CARDS = [("T4", 14.74), ("L4", 22.03), ("A100-40", 39.4), ("A100-80", 79.2)]


@pytest.mark.parametrize("card,total_gb", CARDS)
@pytest.mark.parametrize("util", [0.5, 0.6, 0.7, 0.9])
@pytest.mark.parametrize("max_seq_length", [256, 512, 1024, 2048, 8192])
def test_never_below_table_never_past_the_cache(card, total_gb, util, max_seq_length):
    config = _qwen3_4b()
    tokens, kv_seqs, _, kv_gb = _estimate(config, total_gb, util, max_seq_length)
    table = _table(kv_gb)
    seqs = vllm_utils._kv_sized_max_num_seqs(table, kv_seqs, config)
    assert seqs >= table
    if seqs > table:
        # Raised: every admitted sequence fits at full length inside the estimated cache, with the margin.
        assert seqs * max_seq_length <= tokens * vllm_utils._KV_SIZED_MAX_NUM_SEQS_MARGIN
        assert seqs <= vllm_utils._KV_SIZED_MAX_NUM_SEQS_CEILING


def test_l4_short_context_runs_a_64_row_call_wider():
    # The measured case: Qwen3-4B on an L4 at 0.7, max_seq_length 1024. vLLM profiled 50,752 KV tokens.
    config = _qwen3_4b()
    tokens, kv_seqs, _, kv_gb = _estimate(config, 22.03, 0.7, 1024)
    assert _table(kv_gb) == 32
    seqs = vllm_utils._kv_sized_max_num_seqs(32, kv_seqs, config)
    assert 40 <= seqs <= 50_752 // 1024


def test_hybrid_and_sliding_models_keep_the_table():
    sliding = _qwen3_4b(layer_types = ["sliding_attention", "full_attention"] * 18, sliding_window = 512)
    linear = _qwen3_4b(layer_types = ["linear_attention", "full_attention"] * 18)
    for config in (sliding, linear):
        assert vllm_utils._kv_sized_max_num_seqs(32, 200, config) == 32


def test_kill_switch_and_bad_inputs_keep_the_table(monkeypatch):
    config = _qwen3_4b()
    assert vllm_utils._kv_sized_max_num_seqs(32, 200, config) == vllm_utils._KV_SIZED_MAX_NUM_SEQS_CEILING
    monkeypatch.setenv("UNSLOTH_VLLM_KV_SIZED_MAX_NUM_SEQS", "0")
    assert vllm_utils._kv_sized_max_num_seqs(32, 200, config) == 32
    monkeypatch.delenv("UNSLOTH_VLLM_KV_SIZED_MAX_NUM_SEQS")
    assert vllm_utils._kv_sized_max_num_seqs(32, None, config) == 32
    assert vllm_utils._kv_sized_max_num_seqs(32, 10, config) == 32  # a smaller cache bound never lowers the table


def test_load_vllm_applies_it_only_without_an_explicit_value_and_not_for_vision():
    src = open(vllm_utils.__file__, encoding = "utf-8").read()
    i = src.index("explicit_max_num_seqs = max_num_seqs not in (None, 256)")
    block = src[i:i + 400]
    assert re.search(
        r"if explicit_max_num_seqs: approx_max_num_seqs = max\(int\(max_num_seqs\), 1\)\s*\n\s*elif not is_vision_model:\s*\n"
        r"\s*approx_max_num_seqs = _kv_sized_max_num_seqs\(approx_max_num_seqs, kv_max_num_seqs, mem_config\)",
        block,
    ), block
    # The KV-based bound is the estimate's own value, read before the table overwrites it.
    j = src.index("kv_max_num_seqs = approx_max_num_seqs")
    assert j < src.index("approx_max_num_seqs = max_num_seqs # vLLM default is 256") < i
