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

"""GPT-OSS decode fallback must send byte-packed (fp8_block / nvfp4) expert stacks to the module forward, not the bmm."""

import pytest
import torch

pytest.importorskip("transformers.models.gpt_oss.modeling_gpt_oss")
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssConfig, GptOssMLP

from unsloth_zoo import packed_experts
from unsloth_zoo.temporary_patches import gpt_oss


@pytest.mark.parametrize("fmt", ["fp8_block", "nvfp4"])
def test_byte_packed_experts_use_module_forward(fmt):
    torch.manual_seed(0)
    config = GptOssConfig(hidden_size = 64, intermediate_size = 64, num_local_experts = 4, num_experts_per_tok = 2)
    mlp = GptOssMLP(config).to(torch.bfloat16).eval()
    with torch.no_grad():
        for p in mlp.parameters():
            p.normal_(0, 0.1)
    assert packed_experts.quantize_moe_expert_stacks(mlp, fmt) == 2
    assert packed_experts.is_new_packed_expert_param(mlp.experts.gate_up_proj)
    x = torch.randn(1, 1, 64, dtype = torch.bfloat16)
    sentinel = torch.full_like(x, 7.0)
    calls = []

    def forward(hidden_states):
        calls.append(hidden_states)
        return sentinel, None

    mlp.forward = forward
    with torch.no_grad():
        out = gpt_oss.moe_forward_inference_bf16(mlp, x)
    assert len(calls) == 1 and out is sentinel


def test_dense_experts_keep_bmm_path():
    torch.manual_seed(0)
    config = GptOssConfig(hidden_size = 64, intermediate_size = 64, num_local_experts = 4, num_experts_per_tok = 2)
    mlp = GptOssMLP(config).to(torch.bfloat16).eval()
    assert not gpt_oss._byte_packed_not_mxfp4(mlp.experts.gate_up_proj)
    assert not gpt_oss._byte_packed_not_mxfp4(mlp.experts.down_proj)
