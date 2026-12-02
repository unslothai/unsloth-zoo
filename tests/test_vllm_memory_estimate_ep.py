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

"""Expert parallel vLLM splits the routed experts over the ranks: the KV estimate must charge 1 / ep of them,
not all 128 of Qwen3-30B-A3B's (61 GB on a 48 GB budget left KV = 0)."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import inspect
import pytest
from transformers import Qwen3MoeConfig

from unsloth_zoo import vllm_utils

GB = 1024 ** 3


def _qwen3_30b_a3b(**kwargs):
    kwargs.setdefault("num_hidden_layers", 48)
    return Qwen3MoeConfig(
        vocab_size = 151936, hidden_size = 2048, intermediate_size = 6144, moe_intermediate_size = 768,
        num_experts = 128, num_experts_per_tok = 8, num_attention_heads = 32, num_key_value_heads = 4,
        head_dim = 128, max_position_embeddings = 40960, tie_word_embeddings = False, **kwargs,
    )


def _routed_expert_bytes(config):
    return config.num_hidden_layers * config.num_experts * 3 * config.hidden_size * config.moe_intermediate_size * 2


@pytest.fixture(scope = "module")
def sliced():
    # Real 30B-A3B widths, 2 layers: the meta build of all 48 layers is too slow for a unit test.
    config = _qwen3_30b_a3b(num_hidden_layers = 2)
    return config, {ep: vllm_utils.vllm_weights_memory_usage(config, expert_parallel_size = ep) for ep in (1, 2)}


def test_meta_count_charges_half_the_routed_experts(sliced):
    config, weights = sliced
    routed = _routed_expert_bytes(config)
    assert weights[1] - weights[2] == pytest.approx(routed / 2, rel = 1e-6)
    # Attention, embeddings, lm_head and routers stay whole on every rank.
    assert weights[2] - routed / 2 == pytest.approx(weights[1] - routed, rel = 1e-6)
    assert vllm_utils.vllm_weights_memory_usage(config) == weights[1]


def _estimate(ep, monkeypatch, **kwargs):
    # 2 x 80 GB at gpu_memory_utilization = 0.6: a 48 GB budget per rank.
    monkeypatch.setattr(vllm_utils, "get_mem_info", lambda: (80 * GB, 80 * GB))
    if ep != 1: kwargs["expert_parallel_size"] = ep
    kwargs.setdefault("gpu_memory_utilization", 0.6)
    kwargs.setdefault("max_seq_length", 4096)
    return vllm_utils.approximate_vllm_memory_usage(_qwen3_30b_a3b(), **kwargs)


def test_qwen3_30b_a3b_ep2_on_80gb_leaves_kv_cache(monkeypatch):
    tokens_1, seqs_1, _, kv_1 = _estimate(1, monkeypatch)
    tokens_2, seqs_2, _, kv_2 = _estimate(2, monkeypatch)
    assert kv_1 == 0  # all 128 experts (~57 GiB) do not fit one rank's budget
    assert kv_2 > 10 and tokens_2 > 100_000 and seqs_2 > 1


def test_formula_path_splits_routed_experts(monkeypatch):
    kwargs = dict(account_for_gradients = False, enable_lora = False, cuda_graph_overhead = False,
                  gpu_memory_utilization = 1.0)
    one = _estimate(1, monkeypatch, **kwargs)[3]
    two = _estimate(2, monkeypatch, **kwargs)[3]
    assert two - one == pytest.approx(_routed_expert_bytes(_qwen3_30b_a3b()) / 2 / GB, rel = 1e-3)


def test_uneven_split_charges_the_largest_rank(monkeypatch):
    # vLLM's linear placement gives rank 0 ceil(128 / 3) = 43 experts, not 128 / 3.
    assert vllm_utils._routed_expert_share(_qwen3_30b_a3b(), 3) == 43 / 128
    kwargs = dict(account_for_gradients = False, enable_lora = False, cuda_graph_overhead = False,
                  gpu_memory_utilization = 1.0)
    one = _estimate(1, monkeypatch, **kwargs)[3]
    three = _estimate(3, monkeypatch, **kwargs)[3]
    routed = _routed_expert_bytes(_qwen3_30b_a3b())
    assert three - one == pytest.approx(routed * (1 - 43 / 128) / GB, rel = 1e-3)


def test_expert_lora_buffers_split_too(monkeypatch):
    # vLLM's MoE LoRA stacks hold local_num_experts slices.
    kwargs = dict(account_for_gradients = False, cuda_graph_overhead = False, gpu_memory_utilization = 1.0)
    lora_gap = lambda ep: _estimate(ep, monkeypatch, **kwargs)[3] - \
        _estimate(ep, monkeypatch, enable_lora = False, **kwargs)[3]
    c = _qwen3_30b_a3b()
    expert_lora = c.num_hidden_layers * c.num_experts * 16 * (2 * c.hidden_size + 3 * c.moe_intermediate_size) * 2
    assert lora_gap(2) - lora_gap(1) == pytest.approx(expert_lora / 2 / GB, rel = 1e-2)


def test_load_vllm_passes_the_ep_size_to_the_estimate():
    src = inspect.getsource(vllm_utils.load_vllm)
    sizing = src[src.index("approximate_vllm_memory_usage("):]
    sizing = sizing[:sizing.index("\n    )\n")]
    # Both the meta count and the formula fallback get it.
    assert sizing.count("expert_parallel_size = expert_parallel_size") == 2
