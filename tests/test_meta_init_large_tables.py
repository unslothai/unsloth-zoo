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

"""The memory planner builds the model on meta: a lookup table larger than the RAM must not be allocated on the way."""

import pytest
import torch
from torch.overrides import TorchFunctionMode

from unsloth_zoo.meta_init import init_empty_weights_no_alloc

ROWS, DIM = 1 << 24, 64  # 4 GiB in float32


class _NoLargeHostTensors(TorchFunctionMode):
    """Stands in for a PC with little RAM: a large tensor on the CPU is refused, as its OS would."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        if func is torch.empty and str(kwargs.get("device") or "cpu") == "cpu":
            size = args[0] if args and not isinstance(args[0], int) else args
            if len(size) and torch.Size(size).numel() >= ROWS * DIM:
                raise RuntimeError("DefaultCPUAllocator: can't allocate memory")
        return func(*args, **kwargs)


def test_large_parameters_go_straight_to_meta_and_small_tensors_stay_real():
    with _NoLargeHostTensors(), init_empty_weights_no_alloc():
        table = torch.nn.Embedding(ROWS, DIM)
        small = torch.empty(4).fill_(2.0)
        norm = torch.nn.BatchNorm1d(4)
    assert table.weight.is_meta and table.weight.shape == (ROWS, DIM)
    assert small.tolist() == [2.0] * 4
    assert norm.weight.is_meta and norm.running_var.tolist() == [1.0] * 4
    assert not torch.empty(4).is_meta


def test_planner_sizes_a_qwen4_exp_whose_ngram_table_exceeds_the_ram():
    pytest.importorskip("transformers.models.qwen4_exp.modeling_qwen4_exp")
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    from unsloth_zoo.device_map_planner import build_meta_model

    config = Qwen4ExpTextConfig(
        vocab_size=512, hidden_size=64, num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=16, linear_value_head_dim=16, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=64, shared_expert_intermediate_size=64, hc_count=4, hc_lowrank=16, indexer_n_heads=2,
        indexer_kv_heads=1, indexer_head_dim=16, indexer_budget=16, indexer_compress_ratio=4, ple_layer_ids=[2],
        ngram_size=3, heads_per_ngram=8, ple_embed_dim=1024, ngram_vocab_size_base=ROWS // 16 + 1,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [1, 1, 0],
                         "mrope_interleaved": True, "partial_rotary_factor": 0.25},
        bos_token_id=0, eos_token_id=1, pad_token_id=2,
    )
    config.architectures = ["Qwen4ExpForCausalLM"]
    with _NoLargeHostTensors():
        model, _, _ = build_meta_model("tiny", config=config)
    assert len(model.model.layers) == 4
    assert all(p.is_meta for p in model.parameters())
