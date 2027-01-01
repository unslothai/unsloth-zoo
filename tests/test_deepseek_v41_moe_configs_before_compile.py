# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import types

import pytest
import torch
import torch.nn as nn

from unsloth_zoo.temporary_patches import deepseek_v41, moe_utils, moe_utils_bnb4bit

pytestmark = pytest.mark.usefixtures("triton_moe_on_cpu")

E, H, I, TOP_K = 4, 64, 32, 2


class _Stop(Exception):
    pass


class _Experts(nn.Module):
    _unsloth_already_patched = True

    def __init__(self, dtype):
        super().__init__()
        self.num_experts, self.hidden_dim, self.intermediate_dim = E, H, I
        self.gate_up_proj = nn.Parameter(torch.zeros(E, 2 * I, H, dtype = dtype), requires_grad = False)
        self.down_proj = nn.Parameter(torch.zeros(E, H, I, dtype = dtype), requires_grad = False)


@pytest.fixture
def tuned(monkeypatch):
    cache = pytest.importorskip("unsloth.kernels.moe.autotune_cache")
    pytest.importorskip("unsloth.kernels.moe.grouped_gemm.interface")
    calls = []

    def tune(num_experts, hidden_dim, intermediate_dim, top_k, dtype, weight_dtype = None, device = None):
        calls.append((num_experts, hidden_dim, intermediate_dim, top_k, dtype, weight_dtype))
        return calls[-1], "dX", "dW"

    def stop(*args, **kwargs):
        raise _Stop()

    monkeypatch.setattr(cache, "get_or_autotune_moe_kernels", tune)
    monkeypatch.setattr(moe_utils, "moe_routing_sort", stop)
    monkeypatch.setattr(moe_utils, "_should_use_separated_lora", lambda: False)
    monkeypatch.setattr(moe_utils, "select_moe_backend", lambda: "unsloth_triton")
    monkeypatch.setattr(moe_utils, "get_forward_moe_backend", lambda: moe_utils.forward_moe_backend)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    return calls


def _warm(experts, hidden):
    layer = types.SimpleNamespace(mlp = types.SimpleNamespace(experts = experts, gate = types.SimpleNamespace(top_k = TOP_K)))
    deepseek_v41._warm_triton_moe_configs(layer, hidden)


def _first_call(experts, hidden):
    with pytest.raises(_Stop):
        moe_utils.forward_triton_grouped_gemm(
            experts, hidden, torch.zeros(3, TOP_K, dtype = torch.long), torch.ones(3, TOP_K),
        )


@pytest.mark.parametrize("weights, activations", [
    (torch.bfloat16, torch.bfloat16), (torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16),
])
def test_as_the_first_call_would_set_them(tuned, weights, activations):
    warmed, called = _Experts(weights), _Experts(weights)
    hidden = torch.zeros(3, H, dtype = activations)
    _warm(warmed, hidden)
    _first_call(called, hidden)
    assert tuned[:2] == tuned[2:] and len(tuned) == 4
    assert warmed._unsloth_moe_configs == called._unsloth_moe_configs
    assert warmed._unsloth_moe_configs_key == called._unsloth_moe_configs_key


def test_4_bit_experts_are_set_before_the_first_trace(tuned, monkeypatch):
    packed, decoded = _Experts(torch.bfloat16), _Experts(torch.bfloat16)
    for name in ("gate_up_proj", "down_proj"):
        setattr(packed, name, nn.Parameter(torch.zeros(8, 1, dtype = torch.uint8), requires_grad = False))
    monkeypatch.setattr(moe_utils_bnb4bit, "_moe_uses_bnb4bit_expert_weights", lambda m: m is packed)
    hidden = torch.zeros(3, H, dtype = torch.bfloat16)
    _warm(packed, hidden)
    _first_call(decoded, hidden)
    assert packed._unsloth_moe_configs == decoded._unsloth_moe_configs
    assert packed._unsloth_moe_configs_key == decoded._unsloth_moe_configs_key


def test_other_packed_experts_are_not_tuned(tuned):
    _warm(_Experts(torch.uint8), torch.zeros(3, H, dtype = torch.bfloat16))
    assert tuned == []


def test_mxfp4_experts_run_once_outside_of_the_graphs(tuned, monkeypatch):
    """As in 2026.12.16: else MXFP4 layers compile into 18 graphs instead of 14 and each step is 7% slower (Radeon 8060S)."""
    seen = []

    def forward(experts, x, index, weights):
        seen.append((tuple(x.shape), x.dtype, tuple(index.shape), torch.is_grad_enabled(), torch.compiler.is_compiling()))
        raise RuntimeError("a failure here leaves it to the first compiled call")

    monkeypatch.setattr(moe_utils, "forward_triton_grouped_gemm", forward)
    monkeypatch.setattr(moe_utils, "is_mxfp4_expert_param", lambda weight: weight.dtype == torch.uint8)
    lines = []
    monkeypatch.setattr(deepseek_v41, "logger", types.SimpleNamespace(warning_once = lines.append))
    experts = _Experts(torch.uint8)
    for _ in range(2):
        _warm(experts, torch.zeros(3, H, dtype = torch.bfloat16))
    assert seen == [((1, H), torch.bfloat16, (1, TOP_K), False, False)]
    assert tuned == [] and lines == []


@pytest.mark.parametrize("weights_on, prepared_for", [("cuda:1", "cuda:1"), ("cpu", "cpu")])
def test_the_card_of_the_weights_is_used(tuned, weights_on, prepared_for):
    experts = types.SimpleNamespace(num_experts = E, hidden_dim = H, intermediate_dim = I)
    for name in ("gate_up_proj", "down_proj"):
        setattr(experts, name, types.SimpleNamespace(dtype = torch.bfloat16, device = torch.device(weights_on)))
    deepseek_v41._set_triton_moe_configs(experts, vars(moe_utils), torch.zeros(3, H, dtype = torch.bfloat16), TOP_K)
    assert len(tuned) == 2
    assert experts._unsloth_moe_configs_key == (torch.bfloat16,) * 3 + (torch.device(prepared_for),)


@pytest.mark.parametrize("checkpointed", [True, False])
def test_every_training_layer_is_set_before_it_runs(tuned, monkeypatch, checkpointed):
    checkpoint_layers = pytest.importorskip("transformers.modeling_layers")

    class DeepseekV41DecoderLayer(checkpoint_layers.GradientCheckpointingLayer):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.experts, self.mlp.gate = _Experts(torch.bfloat16), types.SimpleNamespace(top_k = TOP_K)
            self.seen = []

        def forward(self, hidden_states, shared = None):
            self.seen.append(getattr(self.mlp.experts, "_unsloth_moe_configs", None) is not None)
            return hidden_states * hidden_states

    class DeepseekV41PreTrainedModel:
        pass

    modeling = types.SimpleNamespace(
        DeepseekV41DecoderLayer = DeepseekV41DecoderLayer, DeepseekV41PreTrainedModel = DeepseekV41PreTrainedModel,
    )
    monkeypatch.setattr(deepseek_v41, "_modeling", lambda: modeling)
    monkeypatch.setattr(deepseek_v41, "_ORIGINAL_COMPRESSOR", [])
    deepseek_v41.patch_deepseek_v41_gradient_checkpointing()
    layer = DeepseekV41DecoderLayer().train()
    layer.gradient_checkpointing = checkpointed
    x = torch.ones(1, 3, H, requires_grad = True)
    layer(x, shared = {}).sum().backward()
    assert layer.seen == [True] * (2 if checkpointed else 1)
    assert torch.equal(x.grad, torch.full_like(x, 2.0))


def test_a_failed_preparation_says_so(tuned, monkeypatch):
    lines = []
    monkeypatch.setattr(deepseek_v41, "logger", types.SimpleNamespace(warning_once = lines.append))
    experts = _Experts(torch.bfloat16)
    del experts.intermediate_dim
    _warm(experts, torch.zeros(3, H, dtype = torch.bfloat16))
    _warm(experts, torch.zeros(3, H, dtype = torch.bfloat16))
    assert len(lines) == 1 and "AttributeError" in lines[0] and "CheckpointError" in lines[0]
