# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import sys
import types

import pytest
import torch

mu = pytest.importorskip("transformers.modeling_utils")
import transformers

from unsloth_zoo import block_swap

LOADER = "unsloth.models.packed_expert_loader"
STACK = "mlp.experts.unsloth_packed_down_proj_codes"


def _model(layers = 3, dense = ()):
    config = transformers.Qwen3MoeConfig(
        vocab_size = 32, hidden_size = 16, intermediate_size = 32, moe_intermediate_size = 8, num_experts = 4,
        num_experts_per_tok = 2, num_hidden_layers = layers, num_attention_heads = 2, num_key_value_heads = 1, head_dim = 8,
        mlp_only_layers = list(dense),
    )
    with torch.device("meta"):
        return transformers.Qwen3MoeForCausalLM(config)


@pytest.mark.skipif(not hasattr(mu, "get_device"), reason = "Transformers 4 places weights per shard, without get_device")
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


def _load_all_but_the_stacks(state, model):
    """Every chosen layer as it is before its experts are read: its stack on meta, the rest loaded."""
    names = _packed(model, state.n)
    state.bind(model)
    for i in state.indices:
        _load(state, model, names[i])


def _load(state, model, names, place = torch.zeros):
    for n in names:
        owner, _, leaf = n.rpartition(".")
        part = model.get_submodule(owner)
        part._parameters[leaf] = torch.nn.Parameter(place(part._parameters[leaf].shape))
        state.on_param(model, n)


def _fill_stack(state, model, i, place = torch.zeros):
    experts = model.model.layers[i].mlp.experts
    stack = experts._parameters.pop("unsloth_packed_down_proj_codes")
    experts.down_proj = torch.nn.Parameter(place(stack.shape), requires_grad = False)
    block_swap.packed_experts_filled(model, f"model.layers.{i}.mlp.experts")


def _layer_bytes(model, i):
    sizes = [(("unsloth_packed_" in n), p.nbytes) for n, p in model.model.layers[i].named_parameters()]
    return sum(b for _, b in sizes), sum(b for stack, b in sizes if not stack)


@pytest.mark.parametrize("limit, ram", [(None, range(6)), ("100MiB", range(6)), ("one", [0]), ("1KiB", [])])
def test_waiting_layers_take_only_the_host_ram_that_is_there(monkeypatch, limit, ram):
    """Before the first stack is read, all chosen layers wait at once."""
    monkeypatch.delenv("UNSLOTH_OFFLOAD_HOST_LIMIT", raising = False)
    monkeypatch.delenv("UNSLOTH_OFFLOAD_DISK", raising = False)
    monkeypatch.setattr(block_swap, "_host_free", lambda: (2**36, 2**35))
    model, spilled, checks, ram = _model(6), [], [], list(ram)
    disk = block_swap._disk().disk_tier_reason() is None
    if limit == "one" and not disk:
        ram = []
    with block_swap.load_layers_to_host(list(range(6))) as state:
        fit = block_swap._check_host_fit
        monkeypatch.setattr(block_swap, "_check_host_fit", lambda *a, **k: checks.append(a) or fit(*a, **k))
        if limit == "one":
            probe = _model(1)
            with block_swap.load_layers_to_host([0]) as other:
                _load_all_but_the_stacks(other, probe)
                whole, rest = _layer_bytes(probe, 0)
                other.layers = None
            # One whole layer, and the staging and the next layer that the disk tier needs.
            limit = str(whole + 2 * block_swap._disk().staging_slot_bytes(whole) + whole)
            checks.clear()
        if limit is not None:
            monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", limit)
        _load_all_but_the_stacks(state, model)
        assert state.waiting == set(range(6)) and not state.done
        assert state.rest_stays is (len(ram) < 6)
        if state.rest_stays:
            assert sorted(state.waiting_full) == ram
        # One check where everything fits or no disk can help, none after the first layer that stays on the card.
        assert len(checks) == (1 if len(ram) == 6 or not disk else 2 * len(ram) + 2)

        def spill(i, layer):
            spilled.append(i)
            state.done.add(i)
            state.disk.add(i)
            state.done_bytes.append(0)

        monkeypatch.setattr(state, "_spill_layer", spill)
        # These tensors are on the CPU; the layers that stayed are on the card in a real load.
        state.waiting_bytes.update({i: 0 for i in state.waiting if i not in ram})
        if disk:
            for i in range(6):
                _fill_stack(state, model, i)
            assert state.done == set(range(6)) and spilled == [i for i in range(6) if i not in ram]
        state.layers = None


@pytest.fixture
def card(monkeypatch):
    """Makes CPU tensors that say they are on the card until to_ram copies them."""
    kept = []

    class CardTensor(torch.Tensor):
        @property
        def device(self):
            on_card = self.untyped_storage().data_ptr() in {t.untyped_storage().data_ptr() for t in kept}
            return torch.device("cuda", 0) if on_card else torch.Tensor.device.__get__(self)

    def place(shape):
        kept.append(torch.zeros(shape))
        return kept[-1].as_subclass(CardTensor)

    monkeypatch.setattr(block_swap._copies(), "to_ram", lambda t, out = None: t.clone())
    monkeypatch.setattr(block_swap, "_host_free", lambda: (2**36, 2**35))
    monkeypatch.delenv("UNSLOTH_OFFLOAD_HOST_LIMIT", raising = False)
    return place


def _packed(model, layers):
    for i in layers:
        experts = model.model.layers[i].mlp.experts
        experts._parameters.clear()
        stack = torch.nn.Parameter(torch.empty(4, 4096, device = "meta"), requires_grad = False)
        experts.register_parameter("unsloth_packed_down_proj_codes", stack)
    return {i: [f"model.layers.{i}.{n}" for n, _ in layer.named_parameters() if "unsloth_packed_" not in n]
            for i, layer in enumerate(model.model.layers)}


def test_other_ranks_hold_back_only_what_is_still_to_be_copied(monkeypatch, card):
    """A dense layer and a table reach host RAM between the layers that wait for their stacks."""
    model, published = _model(4, dense = [0]), []
    names, table = _packed(model, [1, 2, 3]), model.model.embed_tokens
    monkeypatch.setattr(block_swap, "_publish_host_pending", published.append)
    with block_swap.load_layers_to_host([0, 1, 2, 3]) as state:
        state.bind(model)
        state.embedding_prefixes = {"model.embed_tokens.": table}

        def left():
            return sum(p.nbytes for m in (model.model.layers, table) for p in m.parameters() if p.device.type != "cpu")

        early, copy = [], block_swap._copies().to_ram
        # While a layer is copied, its bytes are still held back.
        monkeypatch.setattr(block_swap._copies(), "to_ram", lambda t, out = None: early.append(published[-1] < left()) or copy(t))
        for step in (names[1], ["model.embed_tokens.weight"], names[0], names[2], names[3]):
            _load(state, model, step, card)
            assert published[-1] == left() > 0
        assert state.waiting == {1, 2, 3} and state.done == {0}
        for i in (1, 2, 3):
            _fill_stack(state, model, i, card)
            assert published[-1] == left()
        assert published[-1] == 0 and state.done == {0, 1, 2, 3} and early and not any(early)


@pytest.mark.parametrize("tier", ["off", "missing"])
def test_without_a_disk_tier_a_refused_load_moves_nothing(monkeypatch, card, tier):
    model = _model(3)
    names = _packed(model, range(3))
    monkeypatch.setenv("UNSLOTH_OFFLOAD_DISK", "0")
    if tier == "missing":
        limit = staticmethod(lambda: 2**10)
        monkeypatch.setattr(block_swap, "_DISK", [type("Tier", (block_swap._NoDiskTier,), {"host_limit_bytes": limit})])
    else:
        monkeypatch.setenv("UNSLOTH_OFFLOAD_HOST_LIMIT", "1KiB")
    with block_swap.load_layers_to_host([0, 1, 2]) as state:
        state.bind(model)
        for i in range(3):
            _load(state, model, names[i], card)
        with pytest.raises(ValueError, match = "UNSLOTH_OFFLOAD_HOST_LIMIT"):
            _fill_stack(state, model, 0, card)
        loaded = [p for p in model.model.layers.parameters() if p.device.type != "meta"]
        assert loaded and all(p.device.type == "cuda" for p in loaded)
        state.layers = None


def test_a_layer_goes_to_disk_while_others_wait_in_host_ram(monkeypatch):
    if block_swap._disk().disk_tier_reason() is not None:
        pytest.skip(reason = "no disk tier here: needs O_DIRECT or unbuffered Windows reads")
    monkeypatch.setattr(block_swap, "_host_free", lambda: (2**36, 2**35))
    state, asked = block_swap._HostLoad([0, 1], "spread"), []
    state.waiting_bytes = {0: 7, 1: 100, 2: 1000}
    state.done.add(2)
    monkeypatch.setattr(block_swap, "_check_host_fit", lambda sizes, on_host = 0: asked.append((sum(sizes), on_host)))
    staging = 2 * block_swap._disk().staging_slot_bytes(50)
    state._ram_or_disk(0, None, [], 50, 50)
    assert asked == [(100 + 50 + staging + 50, 50 + 100)]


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
    monkeypatch.setattr(dataset_num_proc, "_usable_cpus", lambda: 1)
    monkeypatch.setattr(dataset_num_proc, "_cgroup_cpu_quota", lambda: quota)
    before = torch.get_num_threads()
    try:
        torch.set_num_threads(3)
        with host_copy.threads_within_cpu_limit():
            assert torch.get_num_threads() == inside
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)
