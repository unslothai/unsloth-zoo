# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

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
        assert where("model.layers.0.self_attn.some_buffer") == 0
        assert where("lm_head.weight") == 0
        state.layers = None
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
    model = _model()
    layer = model.model.layers[1]
    walks, walk = [], layer.named_parameters
    with block_swap.load_layers_to_host([1]) as state:
        state.bind(model)
        monkeypatch.setattr(layer, "named_parameters", lambda *a, **k: walks.append(1) or walk(*a, **k))
        state.on_param(model, "model.layers.1.input_layernorm.weight")
        assert len(walks) == 1
        state.layers = None


def test_packing_a_layer_stays_within_the_cpu_limit(monkeypatch):
    """A torch thread per core waits at every copy when the container may use fewer cores."""
    from unsloth_zoo import dataset_num_proc, host_copy

    for name in host_copy._OMP_BINDING:
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(dataset_num_proc, "_usable_cpus", lambda: 2)
    before, used, copy = torch.get_num_threads(), [], host_copy.to_ram
    layer = torch.nn.Linear(8, 4, bias = False)
    block = types.SimpleNamespace(params = [layer.weight], devices = ["cpu"], layout = [0], host = [])
    monkeypatch.setattr(host_copy, "to_ram", lambda *a: used.append(torch.get_num_threads()) or copy(*a))
    try:
        torch.set_num_threads(3)
        block_swap._Block.pack(block, {"cpu": torch.zeros(128, dtype = torch.uint8)})
        assert used == [2] and torch.equal(block.host[0], layer.weight) and torch.get_num_threads() == 3
        with pytest.raises(RuntimeError, match = "stop"), host_copy.threads_within_cpu_limit():
            raise RuntimeError("stop")
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)


@pytest.mark.parametrize("quota, inside", [(None, 3), (2.5, 2), (0.5, 1), (8, 3)])
def test_bound_openmp_threads_are_limited_by_the_quota_only(monkeypatch, quota, inside):
    from unsloth_zoo import dataset_num_proc, host_copy

    monkeypatch.setenv("OMP_PROC_BIND", "true")
    monkeypatch.setattr(dataset_num_proc, "_usable_cpus", lambda: 1)   # the mask of a pinned thread
    monkeypatch.setattr(dataset_num_proc, "_cgroup_cpu_quota", lambda: quota)
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(3)
        with host_copy.threads_within_cpu_limit():
            assert torch.get_num_threads() == inside
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)
