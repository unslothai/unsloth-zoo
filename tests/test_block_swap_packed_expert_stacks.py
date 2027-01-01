# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Empty packed expert stacks of layers that load into host RAM are never created on the card."""

import sys
import types

import pytest
import torch

mu = pytest.importorskip("transformers.modeling_utils")
if not hasattr(mu, "get_device"):
    pytest.skip("needs transformers 5", allow_module_level = True)
import transformers

from unsloth_zoo import block_swap

LOADER = "unsloth.models.packed_expert_loader"
STACK = "mlp.experts.unsloth_packed_down_proj_codes"


def _model():
    config = transformers.Qwen3MoeConfig(
        vocab_size = 32, hidden_size = 16, intermediate_size = 32, moe_intermediate_size = 8, num_experts = 4,
        num_experts_per_tok = 2, num_hidden_layers = 3, num_attention_heads = 2, num_key_value_heads = 1, head_dim = 8,
    )
    with torch.device("meta"):
        return transformers.Qwen3MoeForCausalLM(config)


@pytest.mark.parametrize("fills, place", [(True, "meta"), (False, "cpu")])
def test_stacks_of_host_layers_never_start_on_the_card(monkeypatch, fills, place):
    monkeypatch.setitem(sys.modules, LOADER, types.SimpleNamespace(FILLS_HOST_LAYERS = fills))
    before = mu.get_device
    where = lambda name: mu.get_device({"": 0}, name, valid_torch_device = True)
    with block_swap.load_layers_to_host([0, 2]) as state:
        state.bind(_model())
        assert [where(f"model.layers.{i}.{STACK}") for i in range(3)] == [place, 0, place]
        # Everything else keeps its place: the swap moves weights only, so a buffer has to stay on the card.
        assert where("model.layers.0.self_attn.some_buffer") == 0
        assert where("lm_head.weight") == 0
        state.layers = None   # nothing was loaded: no layer to move at the end
    assert mu.get_device is before


def test_a_layer_moves_when_its_experts_are_filled():
    model = _model()
    layer = model.model.layers[1]
    experts = layer.mlp.experts
    for name in list(experts._parameters):
        del experts._parameters[name]
    stack = torch.nn.Parameter(torch.empty(4, 8, device = "meta"), requires_grad = False)
    experts.register_parameter("unsloth_packed_down_proj_codes", stack)
    with block_swap.load_layers_to_host([1]) as state:
        state.bind(model)
        assert block_swap.loads_to_host(model, "model.layers.1.mlp.experts")
        assert not block_swap.loads_to_host(model, "model.layers.2.mlp.experts")
        assert not block_swap.loads_to_host(_model(), "model.layers.1.mlp.experts")
        names = [n for n, _ in layer.named_parameters() if "unsloth_packed_" not in n]
        for n in names:
            assert not state.waiting
            owner, _, leaf = n.rpartition(".")
            part = layer.get_submodule(owner)
            part._parameters[leaf] = torch.nn.Parameter(torch.zeros(part._parameters[leaf].shape))
            state.on_param(model, f"model.layers.1.{n}")
        assert state.waiting == {1} and not state.done
        del experts._parameters["unsloth_packed_down_proj_codes"]
        experts.down_proj = torch.nn.Parameter(torch.zeros(4, 8), requires_grad = False)
        block_swap.packed_experts_filled(model, "model.layers.1.mlp.experts")
        assert state.done == {1}
    assert not block_swap.loads_to_host(model, "model.layers.1.mlp.experts")


def test_layers_without_stacks_cost_no_second_walk(monkeypatch):
    """A layer of separate experts has hundreds of weights, and each of them asks whether it is whole."""
    model = _model()
    layer = model.model.layers[1]
    walks, walk = [], layer.named_parameters
    with block_swap.load_layers_to_host([1]) as state:
        state.bind(model)
        monkeypatch.setattr(layer, "named_parameters", lambda *a, **k: walks.append(1) or walk(*a, **k))
        state.on_param(model, "model.layers.1.input_layernorm.weight")
        assert len(walks) == 1
        state.layers = None   # nothing was loaded: no layer to move at the end
