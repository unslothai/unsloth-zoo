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

# A swapped layer's MXFP4 scales stay on the card, so the offload plan must charge them as resident.

import importlib.util
import sys
import types

import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("accelerate")
GptOssConfig = getattr(transformers, "GptOssConfig", None)
Mxfp4Config = getattr(transformers, "Mxfp4Config", None)
pytestmark = pytest.mark.skipif(GptOssConfig is None or Mxfp4Config is None, reason = "transformers without GPT-OSS")

from unsloth_zoo import device_map_planner as planner
from unsloth_zoo.block_swap import swap_indices

L, E, H, I = 6, 8, 256, 256
# One uint8 scale per 32 values: gate_up (2I x H) and down (H x I) per expert.
SCALES_PER_LAYER = E * (2 * I * H + H * I) // 32


def _meta_model(monkeypatch):
    from accelerate import init_empty_weights
    from transformers import AutoModelForCausalLM
    from transformers.quantizers import AutoHfQuantizer

    config = GptOssConfig(
        num_hidden_layers = L, hidden_size = H, intermediate_size = I, num_local_experts = E,
        num_experts_per_tok = 2, num_attention_heads = 4, num_key_value_heads = 2, head_dim = 64,
        vocab_size = 512, layer_types = ["full_attention"] * L,
    )
    config.quantization_config = Mxfp4Config().to_dict()
    # preprocess_model fetches Triton kernels the meta model never runs.
    def stub(*args, **kwargs):
        return types.SimpleNamespace()

    monkeypatch.setitem(sys.modules, "kernels", types.SimpleNamespace(get_kernel = stub))
    hub = importlib.util.find_spec("transformers.integrations.hub_kernels")
    if hub is not None:
        monkeypatch.setattr("transformers.integrations.hub_kernels.get_kernel", stub, raising = False)
    # transformers 5 keeps MXFP4 packed on a CUDA host only without use_kernels, and on a CPU-only host only
    # with them (otherwise it dequantizes to bf16): build with whichever keeps the codes and scales packed.
    for use_kernels in (False, True):
        quantizer = AutoHfQuantizer.from_config(Mxfp4Config(), pre_quantized = True)
        with init_empty_weights():
            model = AutoModelForCausalLM.from_config(config, torch_dtype = torch.bfloat16)
        quantizer.preprocess_model(
            model = model, device_map = None, keep_in_fp32_modules = [], use_kernels = use_kernels,
        )
        if not quantizer.quantization_config.dequantize:
            return model, quantizer
    pytest.fail("this transformers dequantizes MXFP4 on this host with and without use_kernels")


def _codes_bytes(experts):
    return sum(p.numel() for n, p in experts.named_parameters() if p.dtype == torch.uint8 and not n.endswith("_scales"))


def test_sizes_charge_every_mxfp4_scale(monkeypatch):
    model, quantizer = _meta_model(monkeypatch)
    sizes = planner._compute_module_sizes(model, quantizer)
    experts = model.model.layers[0].mlp.experts
    codes = _codes_bytes(experts)
    assert codes == E * (2 * I * H + H * I) // 2
    assert sizes["model.layers.0.mlp.experts"] >= codes + SCALES_PER_LAYER


def test_swapped_layers_free_their_codes_not_their_scales(monkeypatch):
    model, quantizer = _meta_model(monkeypatch)
    sizes = planner._compute_module_sizes(model, quantizer)
    plan = planner.plan_block_swap(
        model = model, hf_quantizer = quantizer, max_memory = {0: int(sizes[""] * 0.85)},
        reserve_bytes = 0, safety_bytes = 0, headroom_bytes = 0, placement = "spread",
    )
    assert 0 < plan.layers < L
    swapped = swap_indices(L, plan.layers, "spread")
    assert plan.swapped_bytes == sum(sizes[f"model.layers.{i}"] - SCALES_PER_LAYER for i in swapped)


def test_dequantized_mxfp4_is_sized_unchanged(monkeypatch):
    model, quantizer = _meta_model(monkeypatch)
    quantizer.quantization_config.dequantize = True
    assert planner._mxfp4_scale_bytes(model, quantizer) == ({}, {})
    assert planner._mxfp4_scale_bytes(model, None) == ({}, {})
