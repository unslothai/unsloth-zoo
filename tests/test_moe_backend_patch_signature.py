# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import copy
import importlib
import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo.temporary_patches import moe_utils as MU  # noqa: E402
from unsloth_zoo.temporary_patches.utils import can_safely_patch  # noqa: E402

# Zoo swaps these forwards through patch_function, which matches strictly.
_PATCHED_EXPERTS = [
    ("transformers.models.mixtral.modeling_mixtral", "MixtralExperts"),
    ("transformers.models.deepseek_v3.modeling_deepseek_v3", "DeepseekV3NaiveMoe"),
    ("transformers.models.glm4_moe.modeling_glm4_moe", "Glm4MoeNaiveMoe"),
    ("transformers.models.glm4_moe_lite.modeling_glm4_moe_lite", "Glm4MoeLiteNaiveMoe"),
    ("transformers.models.lfm2_moe.modeling_lfm2_moe", "Lfm2MoeExperts"),
    ("transformers.models.ernie4_5_moe.modeling_ernie4_5_moe", "Ernie4_5_MoeExperts"),
    ("transformers.models.step3p7.modeling_step3p7", "Step3p7Experts"),
]


@pytest.mark.parametrize("module_name, class_name", _PATCHED_EXPERTS)
def test_backend_signature_matches_the_experts_forward(module_name, class_name):
    try:
        klass = getattr(importlib.import_module(module_name), class_name)
    except (ImportError, AttributeError):
        pytest.skip(f"{class_name} not in this transformers")
    for backend in (MU.forward_moe_backend, MU.get_forward_moe_backend()):
        ok, reason = can_safely_patch(klass.forward, backend)
        assert ok, f"patch_function would skip {class_name}.forward: {reason}"


def _ergo():
    modeling = pytest.importorskip("transformers.models.ergo.modeling_ergo")
    from transformers.models.ergo.configuration_ergo import ErgoConfig

    config = ErgoConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 48, num_hidden_layers = 2,
        num_attention_heads = 4, num_key_value_heads = 2, head_dim = 8, moe_intermediate_size = 24,
        num_experts = 4, num_experts_per_tok = 2,
    )
    torch.manual_seed(0)
    block = modeling.ErgoMoE(config)
    with torch.no_grad():
        for param in block.parameters():
            param.normal_(0, 0.3)
    assert block.experts.has_post_expert_norm is True and block.experts.has_gate is False
    return block


def _with_implementation(block, implementation, lora):
    block = copy.deepcopy(block)
    block.experts.config = copy.copy(block.experts.config)
    block.experts.config._experts_implementation = implementation
    if not lora:
        return block
    peft = pytest.importorskip("peft")
    torch.manual_seed(7)
    model = peft.get_peft_model(block, peft.LoraConfig(
        r = 2, lora_alpha = 4, target_modules = [], target_parameters = ["experts.up_proj", "experts.down_proj"],
    ))
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.copy_(torch.randn(param.shape, generator = generator) * 0.1)
    return model


@pytest.mark.parametrize("backend", ["native_torch", "grouped_mm"])
@pytest.mark.parametrize("lora", [False, True])
def test_ungated_post_norm_experts_match_eager(backend, lora, monkeypatch):
    # Ergo: up_proj only, with a per-expert post norm; it keeps transformers' forward.
    from unsloth_zoo.temporary_patches.moe_experts_interface import patch_experts_interface

    if backend == "grouped_mm" and not MU._check_torch_grouped_mm_supported():
        pytest.skip("torch._grouped_mm unavailable")
    monkeypatch.setattr(MU, "_SELECTED_MOE_BACKEND", backend)
    monkeypatch.setattr(MU, "_CACHED_FORWARD_MOE_BACKEND", MU.forward_moe_backend)
    patch_experts_interface()
    MU.patch_param_wrapper_for_moe()
    block = _ergo()
    x = torch.randn(2, 5, 32, generator = torch.Generator().manual_seed(1))
    expected = _with_implementation(block, "eager", lora)(x)
    unsloth = _with_implementation(block, "unsloth", lora)
    torch.testing.assert_close(unsloth(x), expected, rtol = 1e-5, atol = 1e-5)
    x = x.clone().requires_grad_(True)
    unsloth(x).pow(2).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
