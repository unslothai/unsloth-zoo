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

"""Qwen3-VL-MoE experts holding packed NVFP4 / MXFP8 stacks (packed_experts.py, transposed like Unsloth's
(E, H, 2I) / (E, I, H) storage) run the grouped-GEMM forward that decodes them, as forward_moe_backend routes them.
Before, the patched forwards sent them to the per-expert loop / Triton kernels, which index the raw codes:
"mat1 and mat2 shapes cannot be multiplied"."""

import pytest
import torch

transformers = pytest.importorskip("transformers")
modeling = pytest.importorskip("transformers.models.qwen3_vl_moe.modeling_qwen3_vl_moe")

from unsloth_zoo import packed_experts as pe
from unsloth_zoo.temporary_patches import qwen3_vl_moe
from unsloth_zoo.temporary_patches.moe_utils import forward_native_moe_loop

if not hasattr(modeling.Qwen3VLMoeTextConfig(), "moe_intermediate_size"):
    pytest.skip("no stacked Qwen3-VL-MoE experts in this transformers", allow_module_level = True)

E, H, I, T = 4, 96, 32, 6


def _experts():
    qwen3_vl_moe.patch_qwen3_vl_moe()
    config = modeling.Qwen3VLMoeTextConfig(
        vocab_size = 8, hidden_size = H, intermediate_size = 64, moe_intermediate_size = I,
        num_hidden_layers = 1, num_attention_heads = 2, num_key_value_heads = 1, head_dim = 32,
        num_experts = E, num_experts_per_tok = 2,
    )
    return modeling.Qwen3VLMoeTextExperts(config)


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_packed_stacks_run_the_decoding_forward(fmt):
    torch.manual_seed(0)
    experts = _experts().to(torch.bfloat16)
    packed = _experts().to(torch.bfloat16)
    quantize = pe.quantize_experts_nvfp4 if fmt == "nvfp4" else pe.quantize_experts_mxfp8
    for name, (out_features, in_features) in (("gate_up_proj", (2 * I, H)), ("down_proj", (H, I))):
        rows = torch.randn(E, out_features, in_features) * 0.1  # F.linear rows (E, out, in)
        transposed = tuple(experts._parameters[name].shape) == (E, in_features, out_features)
        q = quantize(rows)
        kwargs = dict(packed_scales = q.packed_scales, packed_transposed = transposed, packed_dtype = torch.bfloat16)
        if fmt == "nvfp4":
            kwargs["packed_global"] = q.packed_global
        param = type(q)(q.data, **kwargs)
        packed._parameters[name] = param
        experts._parameters[name] = torch.nn.Parameter(param.dequantize(torch.bfloat16), requires_grad = False)
        assert tuple(param._original_shape) == tuple(experts._parameters[name].shape)
    hidden = torch.randn(T, H, dtype = torch.bfloat16)
    top_k_index = torch.randint(0, E, (T, 2))
    top_k_weights = torch.rand(T, 2, dtype = torch.bfloat16)
    want = forward_native_moe_loop(experts, hidden, top_k_index, top_k_weights)
    got = qwen3_vl_moe._bnb4bit_experts_forward_or_none(packed, hidden, top_k_index, top_k_weights)
    assert got is not None
    torch.testing.assert_close(got.float(), want.float(), atol = 2e-2, rtol = 2e-2)
    # The patched expert forward (whatever backend this host selects) reaches the same result.
    torch.testing.assert_close(packed(hidden, top_k_index, top_k_weights).float(), want.float(), atol = 2e-2, rtol = 2e-2)


def test_dense_stacks_are_left_to_the_backends():
    experts = _experts()
    hidden = torch.randn(T, H)
    assert qwen3_vl_moe._bnb4bit_experts_forward_or_none(
        experts, hidden, torch.zeros(T, 2, dtype = torch.long), torch.ones(T, 2)
    ) is None
