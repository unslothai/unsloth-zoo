# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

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
    # load_vllm table rows: (KV GB, max_num_seqs).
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
        assert seqs * max_seq_length <= tokens * vllm_utils._KV_SIZED_MAX_NUM_SEQS_MARGIN
        assert seqs <= vllm_utils._KV_SIZED_MAX_NUM_SEQS_CEILING


def test_l4_short_context_runs_a_64_row_call_wider():
    config = _qwen3_4b()
    tokens, kv_seqs, _, kv_gb = _estimate(config, 22.03, 0.7, 1024)
    assert _table(kv_gb) == 32
    seqs = vllm_utils._kv_sized_max_num_seqs(32, kv_seqs, config)
    assert 40 <= seqs <= 50_752 // 1024


def test_hybrid_and_sliding_models_keep_the_table():
    sliding = _qwen3_4b(layer_types = ["sliding_attention", "full_attention"] * 18, sliding_window = 512)
    linear = _qwen3_4b(layer_types = ["linear_attention", "full_attention"] * 18)
    nemotron_h = _qwen3_4b(hybrid_override_pattern = "M-M*")
    jamba = _qwen3_4b(layers_block_type = ["mamba"] * 7 + ["attention"], attn_layer_period = 8)
    falcon_h1 = _qwen3_4b(mamba_d_state = 256, mamba_expand = 2)
    nested = _qwen3_4b(text_config = types.SimpleNamespace(hybrid_override_pattern = "M*"))
    for config in (sliding, linear, nemotron_h, jamba, falcon_h1, nested):
        assert vllm_utils._kv_sized_max_num_seqs(32, 200, config) == 32
    assert vllm_utils._kv_sized_max_num_seqs(32, 200, _qwen3_4b()) == 64


def test_kill_switch_and_bad_inputs_keep_the_table(monkeypatch):
    config = _qwen3_4b()
    assert vllm_utils._kv_sized_max_num_seqs(32, 200, config) == 64  # 2 x table: the graphs the table captures
    monkeypatch.setenv("UNSLOTH_VLLM_KV_SIZED_MAX_NUM_SEQS", "0")
    assert vllm_utils._kv_sized_max_num_seqs(32, 200, config) == 32
    monkeypatch.delenv("UNSLOTH_VLLM_KV_SIZED_MAX_NUM_SEQS")
    assert vllm_utils._kv_sized_max_num_seqs(32, None, config) == 32
    assert vllm_utils._kv_sized_max_num_seqs(32, 10, config) == 32


def test_raise_stays_inside_the_tables_cuda_graphs():
    config = _qwen3_4b()
    for table in (8, 16, 32, 48, 64, 80):
        seqs = vllm_utils._kv_sized_max_num_seqs(table, 10_000, config)
        assert seqs <= vllm_utils._table_cudagraph_capture_size(table) == min(2 * table, 512)


def test_cudagraph_capture_pinned():
    pinned = types.SimpleNamespace(max_cudagraph_capture_size = 64)
    wide = types.SimpleNamespace(max_cudagraph_capture_size = 96)
    default = types.SimpleNamespace(max_cudagraph_capture_size = None)
    assert vllm_utils._cudagraph_capture_pinned(pinned, 32)
    assert not vllm_utils._cudagraph_capture_pinned(wide, 32)
    assert not vllm_utils._cudagraph_capture_pinned(default, 32)
    assert not vllm_utils._cudagraph_capture_pinned(3, 32)   # CompilationConfig build failed: vLLM default range
    assert not vllm_utils._cudagraph_capture_pinned(None, 32)
    # An int only sets the compile mode; vLLM V1 still captures graphs at 2 x max_num_seqs.
    for mode in (0, 1, 2):
        assert not vllm_utils._cudagraph_capture_pinned(mode, 32)
    assert vllm_utils._cudagraph_capture_pinned(2, 32, enforce_eager = True)
    assert vllm_utils._cudagraph_capture_pinned(wide, 32, enforce_eager = True)


def test_load_vllm_wiring():
    src = open(vllm_utils.__file__, encoding = "utf-8").read()
    j = src.index("kv_max_num_seqs = approx_max_num_seqs")
    t = src.index("approx_max_num_seqs = max_num_seqs # vLLM default is 256")
    r = src.index("table_max_num_seqs = approx_max_num_seqs")
    assert j < t < src.index("approx_max_num_seqs = int(approx_max_num_seqs * conservativeness)") < r
    block = src[r:r + 500]
    assert "if not explicit_max_num_seqs and not is_vision_model and user_speculative_config is None:" in block
    assert "_kv_sized_max_num_seqs(approx_max_num_seqs, kv_max_num_seqs, mem_config)" in block
    assert 'compile_flags["max_cudagraph_capture_size"] = _table_cudagraph_capture_size(table_max_num_seqs)' in src
    e = src.index("engine_args = dict(\n            model                  = model_name,")
    guard = src[e - 400:e]
    assert "compilation_config, table_max_num_seqs, enforce_eager)" in guard
    assert "approx_max_num_seqs = table_max_num_seqs" in guard


def test_sm100_keeps_the_table(monkeypatch):
    # Pinning the capture range on SM100 would turn off vLLM's wider default graph grids.
    monkeypatch.setattr(vllm_utils, "_wide_cudagraph_default_device", lambda: True)
    assert vllm_utils._kv_sized_max_num_seqs(32, 200, _qwen3_4b()) == 32
