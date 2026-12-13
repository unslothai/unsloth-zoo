"""GPT-OSS single-token decode on byte-packed expert stacks (UNSLOTH_MOE_EXPERTS_QUANTIZE=fp8_block / nvfp4, or
load_in_fp8 on a 16-bit checkpoint) with no active expert LoRA: the routed kernel declines them, and the bf16 bmm
fallback must hand them to the module forward (which dequantizes) instead of reading the uint8 codes."""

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
