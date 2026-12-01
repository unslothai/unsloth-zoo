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

"""Qwen2-MoE SparseMoeBlock runs the shared Qwen MoE block forward (eager in training) with stock numbers."""

import pytest
import torch

M = pytest.importorskip("transformers.models.qwen2_moe.modeling_qwen2_moe")
if not hasattr(M, "Qwen2MoeTopKRouter"):
    pytest.skip(reason = "transformers < 5 has no Qwen2MoeTopKRouter: the patch is a no-op there", allow_module_level = True)


def _block():
    from transformers import AutoConfig
    cfg = AutoConfig.for_model(
        "qwen2_moe", hidden_size = 64, num_attention_heads = 4, num_key_value_heads = 4, num_hidden_layers = 1,
        moe_intermediate_size = 32, shared_expert_intermediate_size = 96, intermediate_size = 96,
        num_experts = 60, num_experts_per_tok = 4, norm_topk_prob = False, vocab_size = 100,
    )
    cfg._experts_implementation = "eager"  # transformers 5.0 leaves it None outside from_pretrained
    torch.manual_seed(0)
    block = M.Qwen2MoeSparseMoeBlock(cfg).float()
    for p in block.parameters():
        torch.nn.init.normal_(p, std = 0.05)
    return block


def test_qwen2_moe_block_forward_is_patched_and_matches_stock():
    from unsloth_zoo.temporary_patches.qwen2_moe import patch_qwen2_moe
    original = M.Qwen2MoeSparseMoeBlock.forward
    try:
        patch_qwen2_moe()
        forward = M.Qwen2MoeSparseMoeBlock.forward
        assert forward.__module__ == "unsloth_zoo.temporary_patches.qwen2_moe"
        assert getattr(forward, "_unsloth_undisabled", None) is not None
        block = _block()
        x = torch.randn(2, 7, 64)
        with torch.no_grad():
            h = x.view(-1, 64)
            _, weights, ids = block.gate(h)
            stock = block.experts(h, ids, weights) + torch.sigmoid(block.shared_expert_gate(h)) * block.shared_expert(h)
            out = block(x)
        assert out.shape == x.shape
        torch.testing.assert_close(out.reshape(-1, 64), stock, rtol = 0, atol = 1e-6)
    finally:
        M.Qwen2MoeSparseMoeBlock.forward = original
