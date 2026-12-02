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

"""Qwen3-Next vLLM-to-HF GDN extraction: fused in_proj_qkvz / in_proj_ba are aliased whole, not split as in Qwen3.5."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch


def _hf_gdn():
    modeling = pytest.importorskip("transformers.models.qwen3_next.modeling_qwen3_next")
    from transformers import Qwen3NextConfig
    config = Qwen3NextConfig(
        hidden_size = 32, linear_num_key_heads = 2, linear_num_value_heads = 4, linear_key_head_dim = 8,
        linear_value_head_dim = 8, linear_conv_kernel_dim = 4, num_hidden_layers = 1, num_attention_heads = 2,
        num_key_value_heads = 1, head_dim = 16, layer_types = ["linear_attention"],
    )
    torch.manual_seed(0)
    gdn = modeling.Qwen3NextGatedDeltaNet(config, layer_idx = 0).eval()
    with torch.no_grad():
        for p in gdn.parameters():
            p.normal_(0, 0.2)
    return modeling, config, gdn


class _Linear(torch.nn.Module):
    def __init__(self, weight, output_sizes = None):
        super().__init__()
        self.weight = torch.nn.Parameter(weight.detach().clone(), requires_grad = False)
        if output_sizes is not None:
            self.output_sizes = output_sizes


def _vllm_gdn(hf, cls_name = "QwenGatedDeltaNetAttention", interleaved = True):
    gdn = type(cls_name, (torch.nn.Module,), {})()
    if interleaved is not None:
        gdn.gqa_interleaved_layout = interleaved
    gdn.key_dim, gdn.value_dim = hf.key_dim, hf.value_dim
    single = None if interleaved is None else [hf.in_proj_qkvz.weight.shape[0]]
    gdn.in_proj_qkvz = _Linear(hf.in_proj_qkvz.weight, single)
    gdn.in_proj_ba = _Linear(hf.in_proj_ba.weight, None if interleaved is None else [hf.in_proj_ba.weight.shape[0]])
    gdn.conv1d = _Linear(hf.conv1d.weight)
    gdn.dt_bias = torch.nn.Parameter(hf.dt_bias.detach().clone(), requires_grad = False)
    gdn.A_log = torch.nn.Parameter(hf.A_log.detach().clone(), requires_grad = False)
    gdn.norm = _Linear(hf.norm.weight)
    gdn.out_proj = _Linear(hf.out_proj.weight)
    return gdn


def _get_state_dict(prefix, kk, state_dict, module, slice_weights = True):
    state_dict[f"{prefix}.weight"] = module.weight.data


@pytest.mark.parametrize("vllm_version", ["single_shard", "old_column_parallel"])
def test_qwen3_next_gdn_aliases_fused_projections(vllm_version):
    from unsloth_zoo.empty_model import extract_gdn_layers
    modeling, config, hf = _hf_gdn()
    if vllm_version == "single_shard":
        vllm_gdn = _vllm_gdn(hf)
    else:
        vllm_gdn = _vllm_gdn(hf, cls_name = "Qwen3NextGatedDeltaNet", interleaved = None)
    state_dict, quant_state_dict = {}, {}
    extract_gdn_layers(vllm_gdn, "p", state_dict, quant_state_dict, _get_state_dict)

    assert not any(k.startswith(("p.in_proj_qkv.", "p.in_proj_z.", "p.in_proj_b.", "p.in_proj_a.")) for k in state_dict)
    for name in ("in_proj_qkvz", "in_proj_ba"):
        got = state_dict[f"p.{name}.weight"]
        assert got.data_ptr() == getattr(vllm_gdn, name).weight.data_ptr()  # shared, not copied
        assert quant_state_dict[f"p.{name}.weight"] is got

    rebuilt = modeling.Qwen3NextGatedDeltaNet(config, layer_idx = 0).eval()
    rebuilt.load_state_dict({k[len("p."):]: v for k, v in state_dict.items()}, strict = True)
    x = torch.randn(2, 5, config.hidden_size)
    with torch.no_grad():
        torch.testing.assert_close(rebuilt(x), hf(x), rtol = 0, atol = 0)



def test_qwen3_next_gdn_row_fp8_is_hf_oriented():
    # vLLM's online row FP8 (load_in_fp8 = True) keeps the weight transposed, (in, out), with an [out, 1] scale.
    from unsloth_zoo.empty_model import extract_gdn_layers
    _, _, hf = _hf_gdn()
    gdn = _vllm_gdn(hf)
    for name in ("in_proj_qkvz", "in_proj_ba"):
        w = getattr(hf, name).weight.detach()
        layer = _Linear(w.to(torch.float8_e4m3fn).t(), [w.shape[0]])
        layer.weight_scale = torch.nn.Parameter(torch.ones(w.shape[0], 1), requires_grad = False)
        setattr(gdn, name, layer)
    state_dict, quant_state_dict = {}, {}
    extract_gdn_layers(gdn, "p", state_dict, quant_state_dict, _get_state_dict)
    for name in ("in_proj_qkvz", "in_proj_ba"):
        got = quant_state_dict[f"p.{name}.weight"]
        assert got.shape == getattr(hf, name).weight.shape
        assert got.data_ptr() == getattr(gdn, name).weight.data_ptr()
        assert quant_state_dict[f"p.{name}.weight_scale"].shape == (got.shape[0], 1)

def test_qwen3_5_gdn_still_split():
    from unsloth_zoo.empty_model import extract_gdn_layers
    _, _, hf = _hf_gdn()
    gdn = _vllm_gdn(hf, interleaved = False)
    k, v = hf.key_dim, hf.value_dim
    gdn.in_proj_qkvz = _Linear(torch.randn(2 * k + 2 * v, 32), [k, k, v, v])
    state_dict = {}
    extract_gdn_layers(gdn, "p", state_dict, {}, _get_state_dict)
    assert state_dict["p.in_proj_qkv.weight"].shape[0] == 2 * k + v
    assert state_dict["p.in_proj_z.weight"].shape[0] == v
    assert "p.in_proj_qkvz.weight" not in state_dict


def test_qwen3_next_fused_names_are_layer_templates():
    from unsloth_zoo.empty_model import get_model_layer_config
    names = set(sum(get_model_layer_config(return_non_layered = False).values(), []))
    for name in ("in_proj_qkvz", "in_proj_ba"):
        assert f"model.layers.{{kk}}.linear_attn.{name}" in names
