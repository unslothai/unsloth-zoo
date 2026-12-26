# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""NemotronH's experts (up_proj, down_proj, no gate) with packed stacks give the outputs, the input and routing gradients
and the expert LoRA gradients of transformers' own forward over the decoded stacks."""

import pytest
import torch

nemotron = pytest.importorskip("transformers.models.nemotron_h.modeling_nemotron_h")
if not hasattr(getattr(getattr(nemotron, "NemotronHExperts", None), "forward", None), "__wrapped__"):
    pytest.skip("this transformers has no choice of experts implementation for Nemotron-H", allow_module_level = True)

from transformers import NemotronHConfig

from unsloth_zoo.packed_experts import (
    is_new_packed_expert_param, quantize_experts_fp8_block, quantize_experts_mxfp8, quantize_experts_nvfp4,
)
from unsloth_zoo.temporary_patches import moe_experts_interface as interface
from unsloth_zoo.temporary_patches import moe_utils as mu

E, H, I, D = 6, 64, 96, 32
QUANTIZE = {
    "nvfp4": quantize_experts_nvfp4,
    "mxfp8": quantize_experts_mxfp8,
    "fp8_row": lambda rows, dtype: quantize_experts_fp8_block(rows, dtype = dtype, block = (1, rows.shape[2])),
}


@pytest.fixture(autouse = True)
def _patched():
    interface.patch_experts_interface()
    mu.patch_param_wrapper_for_moe()


class _Block(torch.nn.Module):
    def __init__(self, experts):
        super().__init__()
        self.experts = experts

    def forward(self, *args):
        return self.experts(*args)


def _pair(fmt, latent, dtype = torch.float32):
    config = NemotronHConfig(
        vocab_size = 32, hidden_size = H, layers_block_type = ["moe"], num_hidden_layers = 1, intermediate_size = 64,
        moe_intermediate_size = I, moe_shared_expert_intermediate_size = I, n_routed_experts = E,
        num_experts_per_tok = 2, num_attention_heads = 2, num_key_value_heads = 2, moe_latent_size = latent,
    )
    config._experts_implementation = "unsloth"
    packed, dense = nemotron.NemotronHExperts(config), nemotron.NemotronHExperts(config)
    assert interface.runs_packed_ungated_experts(packed)
    generator = torch.Generator().manual_seed(1)
    for name in ("up_proj", "down_proj"):
        shape = getattr(dense, name).shape
        param = QUANTIZE[fmt](torch.randn(shape, generator = generator) * 0.05, dtype = dtype)
        packed._parameters[name] = param
        dense._parameters[name] = torch.nn.Parameter(param.dequantize(dtype), requires_grad = False)
    return _Block(packed), _Block(dense), latent or H


def _batch(width, tokens = 24):
    generator = torch.Generator().manual_seed(2)
    hidden = torch.randn(tokens, width, generator = generator)
    index = torch.rand(tokens, E - 1, generator = generator).topk(2).indices   # the last expert gets no token
    return hidden, index, torch.rand(tokens, 2, generator = generator)


def _step(model, hidden, index, weights, grad):
    hidden, weights = hidden.clone().requires_grad_(), weights.clone().requires_grad_()
    out = model(hidden, index, weights)
    assert out.dtype == hidden.dtype
    (out * grad).sum().backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.grad is not None}
    return {"out": out.detach(), "input": hidden.grad, "routing": weights.grad, **grads}


def _lora(model, dtype = torch.float32):
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(model, LoraConfig(r = 4, lora_alpha = 8, target_modules = [], target_parameters = [
        "experts.up_proj", "experts.down_proj"]))
    generator = torch.Generator().manual_seed(3)
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.data = torch.randn(p.shape, generator = generator, dtype = dtype) * 0.05
    return model


@pytest.mark.parametrize("latent", (None, D))
@pytest.mark.parametrize("lora", (False, True))
@pytest.mark.parametrize("fmt", sorted(QUANTIZE))
def test_a_step_is_that_of_the_decoded_experts(fmt, lora, latent, monkeypatch):
    # A CPU without native bfloat16 computes the experts in float32: compare the products, not bfloat16 rounding.
    monkeypatch.setattr(mu, "moe_compute_dtype", lambda hidden: hidden.dtype)
    packed, dense, width = _pair(fmt, latent)
    if lora:
        packed, dense = _lora(packed), _lora(dense)
    batch = _batch(width)
    grad = torch.randn(batch[0].shape, generator = torch.Generator().manual_seed(4))
    ran, forward = [], mu.forward_native_grouped_mm
    monkeypatch.setattr(mu, "forward_native_grouped_mm", lambda *args: ran.append(1) or forward(*args))
    got = _step(packed, *batch, grad)
    assert ran, "the packed stacks took another forward"
    want = _step(dense, *batch, grad)
    assert got.keys() == want.keys() and len(got) == (7 if lora else 3)
    for name in want:
        torch.testing.assert_close(got[name], want[name], rtol = 2e-4, atol = 2e-5, msg = lambda m, n = name: f"{n}: {m}")


def test_the_lora_merges_into_the_decoded_stack():
    packed, dense, width = _pair("nvfp4", None)
    packed, dense = _lora(packed), _lora(dense)
    batch = _batch(width)
    with torch.no_grad():
        want = dense(*batch)
        merged = packed.merge_and_unload()
        assert not is_new_packed_expert_param(merged.experts.up_proj)
        torch.testing.assert_close(merged(*batch), want, rtol = 2e-4, atol = 2e-5)
