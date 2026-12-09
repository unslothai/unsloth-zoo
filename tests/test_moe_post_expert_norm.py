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

"""Experts declaring has_post_expert_norm (Muse Spark) normalize each expert's output before the
routing weights: the 'unsloth' experts implementation must match eager with and without expert LoRA."""

import copy

import pytest
import torch

pytest.importorskip("transformers.models.muse_spark.modeling_muse_spark")

from transformers.models.muse_spark.configuration_muse_spark import MuseSparkTextConfig  # noqa: E402
from transformers.models.muse_spark.modeling_muse_spark import MuseSparkMoE  # noqa: E402

from unsloth_zoo.temporary_patches import moe_utils as MU  # noqa: E402
from unsloth_zoo.temporary_patches.moe_experts_interface import patch_experts_interface  # noqa: E402


def _cpu_backends():
    backends = ["native_torch"]
    try:
        if MU._check_torch_grouped_mm_supported():
            backends.append("grouped_mm")
    except Exception:
        pass
    return backends


@pytest.fixture
def backend(request, monkeypatch):
    if request.param not in _cpu_backends():
        pytest.skip(f"{request.param} unavailable here")
    monkeypatch.setattr(MU, "_SELECTED_MOE_BACKEND", request.param)
    monkeypatch.setattr(MU, "_CACHED_FORWARD_MOE_BACKEND", MU.forward_moe_backend)
    return request.param


def _block():
    config = MuseSparkTextConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 48, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8, moe_intermediate_size = 24,
        num_local_experts = 4, num_experts_per_tok = 2, moe_hidden_size = 16,
        bos_token_id = None, eos_token_id = None,
    )
    torch.manual_seed(0)
    block = MuseSparkMoE(config)
    with torch.no_grad():
        for param in block.parameters():
            param.normal_(0, 0.3)
    assert block.experts.has_post_expert_norm is True
    return block


def _with_implementation(block, implementation, lora):
    block = copy.deepcopy(block)
    block.experts.config = copy.copy(block.experts.config)
    block.experts.config._experts_implementation = implementation
    if not lora:
        return block
    peft = pytest.importorskip("peft")
    config = peft.LoraConfig(
        r = 2, lora_alpha = 4, target_modules = [],
        target_parameters = ["experts.gate_up_proj", "experts.down_proj"],
    )
    torch.manual_seed(7)  # lora_A draws from the global generator: both arms must hold the same adapter.
    model = peft.get_peft_model(block, config)
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:  # zero-initialised B would hide the adapter
                param.copy_(torch.randn(param.shape, generator = generator) * 0.1)
    return model


def _inputs():
    return torch.randn(2, 5, 32, generator = torch.Generator().manual_seed(1))


@pytest.mark.parametrize("backend", ["native_torch", "grouped_mm"], indirect = True)
@pytest.mark.parametrize("lora", [False, True])
def test_unsloth_experts_match_eager_with_post_expert_norm(backend, lora):
    patch_experts_interface()
    MU.patch_param_wrapper_for_moe()
    block, x = _block(), _inputs()
    expected = _with_implementation(block, "eager", lora)(x)
    unsloth = _with_implementation(block, "unsloth", lora)
    out = unsloth(x)
    torch.testing.assert_close(out, expected, rtol = 1e-5, atol = 1e-5)

    x = x.clone().requires_grad_(True)
    unsloth(x).pow(2).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@pytest.mark.parametrize("backend", ["native_torch", "grouped_mm"], indirect = True)
def test_backend_applies_the_norm_before_the_routing_weights(backend):
    experts = _block().experts
    g = torch.Generator().manual_seed(2)
    hidden = torch.randn(6, 16, generator = g)
    top_k_index = torch.stack([torch.randperm(4, generator = g)[:2] for _ in range(6)])
    top_k_weights = torch.rand(6, 2, generator = g)
    experts.config._experts_implementation = "eager"
    expected = experts(hidden, top_k_index, top_k_weights)
    torch.testing.assert_close(MU.forward_moe_backend(experts, hidden, top_k_index, top_k_weights), expected)


@pytest.mark.parametrize("backend", ["native_torch", "grouped_mm"], indirect = True)
def test_experts_without_the_flag_skip_the_post_norm_route(backend, monkeypatch):
    experts = _block().experts
    experts.has_post_expert_norm = False
    g = torch.Generator().manual_seed(2)
    hidden = torch.randn(6, 16, generator = g)
    top_k_index = torch.stack([torch.randperm(4, generator = g)[:2] for _ in range(6)])
    top_k_weights = torch.rand(6, 2, generator = g)
    expected = MU.forward_moe_backend(experts, hidden, top_k_index, top_k_weights)

    def _never(*args, **kwargs):
        raise AssertionError("experts without has_post_expert_norm took the post-norm route")

    monkeypatch.setattr(MU, "forward_moe_backend_post_expert_norm", _never, raising = False)
    out = MU.forward_moe_backend(experts, hidden, top_k_index, top_k_weights)
    torch.testing.assert_close(out, expected, rtol = 0, atol = 0)
    # The skipped norm is what separates the routes: an unnormed eager reference matches.
    if hasattr(type(experts), "_apply_post_expert_norm"):  # transformers 5.26+
        monkeypatch.setattr(type(experts), "_apply_post_expert_norm", lambda self, proj_out, expert_ids: proj_out)
    else:
        monkeypatch.setattr(experts, "post_expert_norm", torch.nn.Identity())
    experts.config._experts_implementation = "eager"
    torch.testing.assert_close(out, experts(hidden, top_k_index, top_k_weights))


def test_bnb4bit_experts_apply_the_post_expert_norm():
    pytest.importorskip("bitsandbytes")
    from bitsandbytes.nn import Params4bit
    from transformers import BitsAndBytesConfig

    from unsloth_zoo.temporary_patches import moe_utils_bnb4bit as mb

    patch_experts_interface()
    experts = _block().experts
    experts.config._experts_implementation = "unsloth"
    holder = torch.nn.Module()
    holder.experts = experts
    dense = {name: getattr(experts, name).detach().clone() for name in ("gate_up_proj", "down_proj")}
    mb.replace_expert_params_with_bnb_params(holder, quantization_config = BitsAndBytesConfig(
        load_in_4bit = True, bnb_4bit_quant_type = "nf4", bnb_4bit_compute_dtype = torch.float32,
    ))
    try:
        for name, value in dense.items():
            param = Params4bit(value, requires_grad = False, quant_type = "nf4", blocksize = 64).to("cpu")
            param._original_shape = value.shape
            setattr(experts, name, param)
        assert mb._moe_uses_bnb4bit_expert_weights(experts)
    except Exception as exc:
        pytest.skip(f"bitsandbytes 4-bit unavailable on CPU: {exc}")

    reference = copy.deepcopy(_block().experts)
    reference.config._experts_implementation = "eager"
    with torch.no_grad():
        for name in dense:
            getattr(reference, name).copy_(mb._dequantize_bnb4bit_expert_weights(getattr(experts, name), torch.float32))
    g = torch.Generator().manual_seed(2)
    hidden = torch.randn(6, 16, generator = g)
    top_k_index = torch.stack([torch.randperm(4, generator = g)[:2] for _ in range(6)])
    top_k_weights = torch.rand(6, 2, generator = g)
    out = experts(hidden, top_k_index, top_k_weights)
    # The 4-bit backend computes at its own precision; a missing norm is off by the size of the output itself.
    torch.testing.assert_close(out, reference(hidden, top_k_index, top_k_weights), rtol = 5e-2, atol = 5e-2)
