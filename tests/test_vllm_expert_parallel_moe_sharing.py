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
import sys, os, types
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch

from unsloth_zoo.empty_model import vllm_moe_expert_descriptor

E, I, H, EP = 8, 16, 32, 2


def _routed(ep_rank = 0, ep_size = EP, local = E // EP, placement = "linear", expert_map = None, use_ep = True):
    routed = torch.nn.Module()
    routed.w13_weight = torch.nn.Parameter(torch.randn(local, 2 * I, H, dtype = torch.bfloat16), requires_grad = False)
    routed.w2_weight = torch.nn.Parameter(torch.randn(local, H, I, dtype = torch.bfloat16), requires_grad = False)
    routed.quant_method = types.SimpleNamespace(unquantized_backend = types.SimpleNamespace(name = "TRITON"))
    routed.expert_map_manager = types.SimpleNamespace(use_ep = use_ep, ep_size = ep_size, ep_rank = ep_rank)
    routed.local_num_experts = local
    routed.global_num_experts = E
    routed.expert_placement_strategy = placement
    if expert_map is None:
        expert_map = torch.full((E,), -1, dtype = torch.int32)
        expert_map[ep_rank * local:(ep_rank + 1) * local] = torch.arange(local, dtype = torch.int32)
    routed.register_buffer("_expert_map", expert_map, persistent = False)
    return routed


def _cfg():
    return types.SimpleNamespace(num_experts = E, moe_intermediate_size = I, hidden_size = H)


@pytest.mark.parametrize("rank", [0, 1])
def test_linear_expert_parallel_block_is_shared(rank):
    routed = _routed(ep_rank = rank)
    found = vllm_moe_expert_descriptor(routed, "layer 0", _cfg())
    assert found["scheme"] == "16bit"
    assert found["w13"] is routed.w13_weight and found["w2"] is routed.w2_weight


def test_round_robin_expert_map_is_refused():
    expert_map = torch.full((E,), -1, dtype = torch.int32)
    expert_map[0::EP] = torch.arange(E // EP, dtype = torch.int32)
    with pytest.raises(NotImplementedError, match = "contiguous split"):
        vllm_moe_expert_descriptor(_routed(expert_map = expert_map, placement = "round_robin"), "layer 0", _cfg())
    with pytest.raises(NotImplementedError, match = "contiguous split"):  # the map is checked, not only the name
        vllm_moe_expert_descriptor(_routed(expert_map = expert_map), "layer 0", _cfg())


def test_uneven_expert_parallel_split_is_refused():
    with pytest.raises(NotImplementedError, match = "contiguous split"):
        vllm_moe_expert_descriptor(_routed(ep_size = 3, local = 3), "layer 0", _cfg())


def test_full_stack_without_expert_parallel_unchanged():
    routed = _routed(use_ep = False, local = E, ep_size = 1)
    assert vllm_moe_expert_descriptor(routed, "layer 0", _cfg())["w13"] is routed.w13_weight
    with pytest.raises(NotImplementedError, match = "cannot rebuild MoE experts"):
        vllm_moe_expert_descriptor(_routed(use_ep = False), "layer 0", _cfg())


def _vllm_utils():
    return pytest.importorskip("unsloth_zoo.vllm_utils", exc_type = ImportError)


def test_expert_parallel_engine_args_refuse_what_is_not_proven():
    vu = _vllm_utils()
    pytest.importorskip("vllm")
    with pytest.raises(NotImplementedError, match = "torchrun"):
        vu._vllm_expert_parallel_engine_args(None, False, False)
    with pytest.raises(NotImplementedError, match = "torchrun"):
        vu._vllm_expert_parallel_engine_args((0, 0, 1), False, False)
    with pytest.raises(NotImplementedError, match = "standby"):
        vu._vllm_expert_parallel_engine_args((0, 0, 2), True, False)
    with pytest.raises(NotImplementedError, match = "max_loras = 2"):
        vu._vllm_expert_parallel_engine_args((0, 0, 2), False, False, 2)
    with pytest.raises(NotImplementedError, match = "synchronous LLM"):
        vu._vllm_expert_parallel_engine_args((0, 0, 2), False, True)
    args = vu._vllm_expert_parallel_engine_args((1, 1, 2), False, False)
    assert args["data_parallel_size"] == 2 and args["enable_expert_parallel"] is True
    assert args["expert_placement_strategy"] == "linear" and args["tensor_parallel_size"] == 1


def test_expert_parallel_save_lora_refuses_rank_local_adapter():
    vu = _vllm_utils()
    model = torch.nn.Linear(2, 2)
    model.__dict__["_unsloth_ep"] = object()
    with pytest.raises(NotImplementedError, match = "save_pretrained"):
        vu.save_lora(model, "/nonexistent")


def test_expert_parallel_generate_batches_joins_every_peer_call(monkeypatch):
    vu = _vllm_utils()
    calls = []

    class LLM:
        _unsloth_batches = 2
        _unsloth_expert_parallel = 2

        def generate(self, batch, *args, **kwargs):
            calls.append(list(batch))
            return list(batch)

    monkeypatch.setattr(vu, "_all_reduce_int", lambda value, op, group = None: 3)
    selected = []
    LLM._unsloth_ep_select_lora = staticmethod(selected.append)
    assert vu.generate_batches(LLM(), ["a", "b", "c"], lora_request = "adapter") == ["a", "b", "c"]
    assert calls == [["a", "b"], ["c"], []] and selected == ["adapter"]
    calls.clear()
    assert vu.generate_batches(LLM(), []) == []
    assert calls == [[], [], []] and selected == ["adapter", None]
    calls.clear()
    del LLM._unsloth_expert_parallel  # not expert parallel: no collective, no padding
    monkeypatch.setattr(vu, "_all_reduce_int", None)
    vu.generate_batches(LLM(), ["a", "b", "c"])
    assert calls == [["a", "b"], ["c"]]


def test_expert_parallel_lora_sync_refuses_an_engine_holding_every_expert():
    vu = _vllm_utils()
    model = torch.nn.Linear(2, 2)
    state = {"x.lora_A.weight": torch.ones(1)}
    assert vu._expert_parallel_full_lora(model, state) is state
    model.__dict__["_unsloth_ep"] = object()
    ep_native = types.ModuleType("unsloth.models.ep_native")
    ep_native.ep_rank_local_full_lora = lambda m, s: {"padded": True}
    saved = sys.modules.get("unsloth.models.ep_native")
    sys.modules["unsloth.models.ep_native"] = ep_native
    try:
        model.vllm_engine = types.SimpleNamespace()
        with pytest.raises(RuntimeError, match = "holds every expert"):
            vu._expert_parallel_full_lora(model, state)
        model.vllm_engine._unsloth_expert_parallel = 2
        assert vu._expert_parallel_full_lora(model, state) == {"padded": True}
    finally:
        if saved is None:
            sys.modules.pop("unsloth.models.ep_native", None)
        else:
            sys.modules["unsloth.models.ep_native"] = saved


def test_expert_parallel_dummy_batch_keeps_resident_adapters():
    """Dummy batches keep the resident LoRA adapter and map their tokens to it, not vLLM's warmup LoRAs."""
    import contextlib
    vu = _vllm_utils()
    calls = []

    class Runner:
        lora_config = object()

        def __init__(self):
            self.lora_manager = types.SimpleNamespace(_adapter_manager = types.SimpleNamespace(lora_index_to_id = [7]))

        def maybe_dummy_run_with_lora(self, *a, **k):
            calls.append("warmup_and_remove_all")
            return contextlib.nullcontext()

        def maybe_select_dummy_loras(self, lora_config, num_scheduled_tokens, mapping_type = None,
                                     num_sampled_tokens = None, num_active_loras = 0):
            calls.append(("select", num_active_loras))
            return contextlib.nullcontext()

        def _set_active_loras(self, sample_mapping, token_mapping, requests, mapping_type = None):
            calls.append(("active", sample_mapping, token_mapping, requests))

        def _dummy_run(self, *a, **k):
            with self.maybe_dummy_run_with_lora(self.lora_config, [2, 1], None, remove_lora = True, num_active_loras = 2):
                calls.append("forward")

    class Worker:
        def __init__(self):
            self.model_runner = Runner()

        def execute_dummy_batch(self):
            self.model_runner._dummy_run(3)

    worker = Worker()
    llm = types.SimpleNamespace(llm_engine = types.SimpleNamespace(
        model_executor = types.SimpleNamespace(driver_worker = types.SimpleNamespace(worker = worker))))
    worker.execute_dummy_batch()
    assert calls == ["warmup_and_remove_all", "forward"]
    calls.clear()
    before = list(vu.EP_DUMMY_BATCHES_KEEPING_LORA)
    vu._keep_loras_in_ep_dummy_batches(llm)
    vu._keep_loras_in_ep_dummy_batches(llm)  # idempotent
    worker.model_runner._set_active_loras((7, 7), (7, 7, 7), {"req"})
    calls.clear()
    worker.execute_dummy_batch()
    assert calls == [("active", (7, 7), (7, 7, 7), set()), "forward"], calls
    assert vu.EP_DUMMY_BATCHES_KEEPING_LORA == [before[0] + 1, before[1] + 1]
    assert "maybe_dummy_run_with_lora" not in worker.model_runner.__dict__
    calls.clear()
    worker.model_runner._set_active_loras((0,), (0,), set())
    calls.clear()
    worker.execute_dummy_batch()
    assert calls == [("select", 0), "forward"], calls  # adapter 7 is resident, but the last real batch used none
    assert vu.EP_DUMMY_BATCHES_KEEPING_LORA == [before[0] + 2, before[1] + 1]
    added = []
    llm.llm_engine.add_lora = added.append
    llm._unsloth_ep_select_lora(types.SimpleNamespace(lora_int_id = 7))
    calls.clear()
    worker.execute_dummy_batch()
    assert len(added) == 1 and calls == [("active", (7, 7), (7, 7, 7), set()), "forward"], calls
    calls.clear()
    worker.model_runner.lora_manager._adapter_manager.lora_index_to_id = [None]
    worker.execute_dummy_batch()
    assert calls == [("select", 0), "forward"], calls
    calls.clear()
    os.environ["UNSLOTH_EP_VLLM_KEEP_DUMMY_LORA"] = "0"
    try:
        worker.execute_dummy_batch()
    finally:
        os.environ.pop("UNSLOTH_EP_VLLM_KEEP_DUMMY_LORA", None)
    assert calls == ["warmup_and_remove_all", "forward"], calls


def _stacked_lora(vu, r, experts, rank = None, ep = EP):
    """A FusedMoE3DWithLoRA adapter in PEFT's layout (A: (experts, r) rows, B: (r, experts) columns). rank: keep only
    that rank's expert block, zero-padded to `experts` (Unsloth's padded sync)."""
    from vllm.lora.lora_model import LoRAModel
    from vllm.lora.lora_weights import LoRALayerWeights
    g = torch.Generator().manual_seed(0)
    full = {
        "base_layer": (torch.randn(r * experts, H, generator = g), torch.randn(2 * I, r * experts, generator = g)),
        "": (torch.randn(r * experts, I, generator = g), torch.randn(H, r * experts, generator = g)),
    }
    loras = {}
    for suffix, (A, B) in full.items():
        if rank is not None:
            block = slice(rank * experts // ep, (rank + 1) * experts // ep)
            A3, B3 = torch.zeros_like(A).view(experts, r, -1), torch.zeros_like(B).view(-1, r, experts)
            A3[block] = A.view(experts, r, -1)[block]
            B3[..., block] = B.view(-1, r, experts)[..., block]
            A, B = A3.flatten(0, 1), B3.flatten(1, 2)
        name = "model.layers.0.mlp.experts" + ("." + suffix if suffix else "")
        loras[name] = LoRALayerWeights(name, r, 2 * r, A.clone(), B.clone())
    return LoRAModel(1, r, loras)


def _rank_local_lora(vu, r, rank):
    """This rank's rows of the same adapter, as Unsloth's rank-local sync sends them."""
    from vllm.lora.lora_model import LoRAModel
    from vllm.lora.lora_weights import LoRALayerWeights
    padded = _stacked_lora(vu, r, E, rank)
    loras = {}
    block = slice(rank * (E // EP), (rank + 1) * (E // EP))
    for name, w in padded.loras.items():
        A = w.lora_a.view(E, r, -1)[block].flatten(0, 1)
        B = w.lora_b.view(-1, r, E)[..., block].flatten(1, 2)
        loras[name] = LoRALayerWeights(name, r, 2 * r, A.clone(), B.clone())
    return LoRAModel(1, r, loras)


def _ep_manager(rank, r):
    from vllm.lora.model_manager import LoRAModelManager
    manager = object.__new__(LoRAModelManager)
    manager.__dict__.update(_is_3d_moe_model = True, is_pooling_model = False, supports_mm = False)
    module = types.SimpleNamespace(
        w13_lora_a_stacked = [torch.zeros(1, E // EP, r, H)], local_num_experts = E // EP,
        global_num_experts = E, ep_rank = rank, use_ep = True,
    )
    manager.modules = {"model.layers.0.mlp.experts": module}
    return manager, module


@pytest.mark.parametrize("rank", [0, 1])
def test_expert_parallel_rank_local_lora_stacks_like_the_padded_one(rank, monkeypatch):
    """vLLM's FusedMoE3DWithLoRA stack built from this rank's rows only is bitwise the stack of the padded adapter."""
    pytest.importorskip("vllm.lora.model_manager")
    from vllm.lora.model_manager import LoRAModelManager
    vu = _vllm_utils()
    r, name = 4, "model.layers.0.mlp.experts"
    manager, module = _ep_manager(rank, r)
    import torch.distributed as dist
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda *a, **k: rank)
    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: EP)
    monkeypatch.setattr(vu, "_get_vllm_lora_manager", lambda *a, **k: manager)
    model = torch.nn.Linear(2, 2)

    padded = _stacked_lora(vu, r, E, rank)
    LoRAModelManager._stack_moe_lora_weights(manager, padded, module, name)  # vLLM as is, the 1-GPU shape
    assert vu._vllm_takes_rank_local_expert_lora(model)
    before = vu.EP_VLLM_RANK_LOCAL_STACKS[0]
    local = _rank_local_lora(vu, r, rank)
    manager._stack_moe_lora_weights(local, module, name)
    assert vu.EP_VLLM_RANK_LOCAL_STACKS[0] - before == 1
    want, got = padded.loras[name], local.loras[name]
    assert len(want.lora_a) == len(got.lora_a) == 2
    for a, b in zip(want.lora_a + want.lora_b, got.lora_a + got.lora_b):
        assert a.shape == b.shape and torch.equal(a, b)
        assert a.shape[0] == E // EP and bool(a.abs().sum() > 0)
    # The padded adapter still goes through vLLM's own slice when the wrapper is installed.
    again = _stacked_lora(vu, r, E, rank)
    manager._stack_moe_lora_weights(again, module, name)
    assert vu.EP_VLLM_RANK_LOCAL_STACKS[0] - before == 1
    for a, b in zip(want.lora_a + want.lora_b, again.loras[name].lora_a + again.loras[name].lora_b):
        assert torch.equal(a, b)


def test_expert_parallel_rank_local_lora_only_for_sharded_engines(monkeypatch):
    """Rank-local LoRA only where every vLLM expert LoRA layer holds this rank's block; else the padded adapter."""
    pytest.importorskip("vllm.lora.model_manager")
    vu = _vllm_utils()
    import torch.distributed as dist
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_rank", lambda *a, **k: 1)
    monkeypatch.setattr(dist, "get_world_size", lambda *a, **k: EP)
    model = torch.nn.Linear(2, 2)
    manager, module = _ep_manager(1, 4)
    monkeypatch.setattr(vu, "_get_vllm_lora_manager", lambda *a, **k: manager)
    assert vu._vllm_takes_rank_local_expert_lora(model)
    monkeypatch.setenv("UNSLOTH_EP_VLLM_RANK_LOCAL_LORA", "0")
    assert not vu._vllm_takes_rank_local_expert_lora(model)
    monkeypatch.delenv("UNSLOTH_EP_VLLM_RANK_LOCAL_LORA")
    for field, value in (("use_ep", False), ("local_num_experts", E), ("ep_rank", 0)):
        saved = getattr(module, field)
        setattr(module, field, value)  # holds every expert / another rank's block
        assert not vu._vllm_takes_rank_local_expert_lora(model), field
        setattr(module, field, saved)
    manager._is_3d_moe_model = False  # vLLM's 2D wrapper: not this path
    assert not vu._vllm_takes_rank_local_expert_lora(model)

    # The sync asks unsloth for rank-local rows only on such an engine, and only if unsloth can give them.
    manager._is_3d_moe_model = True
    model.__dict__["_unsloth_ep"] = object()
    model.vllm_engine = types.SimpleNamespace(_unsloth_expert_parallel = 2)
    ep_native = types.ModuleType("unsloth.models.ep_native")
    saved = sys.modules.get("unsloth.models.ep_native")
    sys.modules["unsloth.models.ep_native"] = ep_native
    try:
        ep_native.ep_rank_local_full_lora = lambda m, s, rank_local = False: {"rank_local": rank_local}
        assert vu._expert_parallel_full_lora(model, {}) == {"rank_local": True}
        module.use_ep = False
        assert vu._expert_parallel_full_lora(model, {}) == {"rank_local": False}
        module.use_ep = True
        ep_native.ep_rank_local_full_lora = lambda m, s: {"padded": True}  # an older unsloth
        assert vu._expert_parallel_full_lora(model, {}) == {"padded": True}
    finally:
        if saved is None:
            sys.modules.pop("unsloth.models.ep_native", None)
        else:
            sys.modules["unsloth.models.ep_native"] = saved
