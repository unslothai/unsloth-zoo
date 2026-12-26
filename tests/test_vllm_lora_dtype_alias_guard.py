# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Adapter dtype equal to vLLM's model dtype aliases training weights; never drop the fp32 upcast."""
import pytest
import torch
import torch.nn as nn

from unsloth_zoo.training_utils import prepare_model_for_training


class _Cfg:
    def __init__(self, dtype):
        self.torch_dtype = dtype
        self.model_type = "llama"


class _LoRALinear(nn.Module):
    def __init__(self, d_in, d_out, r):
        super().__init__()
        self.base_layer = nn.Linear(d_in, d_out, bias = False)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(d_in, r, bias = False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(r, d_out, bias = False)})

    def forward(self, x):
        return self.base_layer(x) + self.lora_B["default"](self.lora_A["default"](x))


class _TinyLoRA(nn.Module):

    def __init__(self, dtype, d_in = 16, d_out = 12, r = 4):
        super().__init__()
        self.embed_tokens = nn.Embedding(8, d_in)
        self.q_proj = _LoRALinear(d_in, d_out, r)
        self.to(dtype)
        for name, param in self.named_parameters():
            param.requires_grad_(".lora_A." in name or ".lora_B." in name)
        self.config = _Cfg(dtype)

    def get_input_embeddings(self):
        return self.embed_tokens

    def forward(self, x):
        return self.q_proj(x)


def _lora_dtypes(model):
    return {p.dtype for n, p in model.named_parameters() if "lora_" in n}


def _vllm_lora_dtype_for(model_dtype):
    """vLLM resolves lora_dtype None or auto to the model dtype; unsloth never passes it."""
    return model_dtype


@pytest.mark.parametrize("model_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("float32_mixed_precision", [True, False])
def test_adapter_dtype_never_matches_the_vllm_hot_load_dtype(
    model_dtype, float32_mixed_precision,
):
    model = _TinyLoRA(model_dtype)
    prepare_model_for_training(
        model,
        use_gradient_checkpointing = False,
        float32_mixed_precision = float32_mixed_precision,
    )

    engine_dtype = _vllm_lora_dtype_for(model_dtype)
    for dtype in _lora_dtypes(model):
        assert dtype != engine_dtype, (
            f"LoRA adapter is {dtype}, which is exactly what vLLM will hot-load it as "
            f"({engine_dtype}). tensor.to(dtype) becomes a no-op, the engine aliases "
            "the training weights, and LoRALayerWeights.optimize() scales them in "
            "place on every generation. Either restore the float32 upcast in "
            "prepare_model_for_training, or make load_lora ship detached clones."
        )


@pytest.mark.parametrize("model_dtype", [torch.bfloat16, torch.float16])
def test_adapter_is_upcast_to_float32(model_dtype):
    model = _TinyLoRA(model_dtype)
    prepare_model_for_training(
        model, use_gradient_checkpointing = False, float32_mixed_precision = False,
    )
    assert _lora_dtypes(model) == {torch.float32}, (
        f"expected the adapter upcast to float32, got {_lora_dtypes(model)}. The "
        "`upcast = True` arm for .lora_A./.lora_B. in prepare_model_for_training is "
        "what keeps the adapter dtype away from vLLM's lora_dtype."
    )


def test_frozen_base_weights_are_not_upcast():
    model = _TinyLoRA(torch.bfloat16)
    prepare_model_for_training(model, use_gradient_checkpointing = False)
    assert model.q_proj.base_layer.weight.dtype == torch.bfloat16


def test_aliasing_is_what_the_dtype_gap_prevents():
    training_weight = torch.randn(8, 4, dtype = torch.float32)

    same = training_weight.to(device = None, dtype = torch.float32)
    assert same.data_ptr() == training_weight.data_ptr(), \
        "matching dtype must alias, or the premise of this file is wrong"

    different = training_weight.to(device = None, dtype = torch.bfloat16)
    assert different.data_ptr() != training_weight.data_ptr()

    before = training_weight.clone()
    same *= 2.0
    assert not torch.equal(training_weight, before), \
        "in-place scaling through the alias must reach the training weight"
