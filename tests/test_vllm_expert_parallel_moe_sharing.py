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
"""fast_inference under Unsloth's expert parallel: each rank's vLLM engine (data parallel x expert parallel) holds
only its contiguous block of experts, which HF aliases as that rank's local stack; any other expert map is refused.
The engine arguments and the LoRA sync refuse what is not proven."""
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
    expert_map[0::EP] = torch.arange(E // EP, dtype = torch.int32)  # experts 0, 2, 4, 6 on rank 0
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
    with pytest.raises(NotImplementedError, match = "cannot rebuild MoE experts"):  # a local stack without EP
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

    monkeypatch.setattr(vu, "_all_reduce_int", lambda value, op, group = None: 3)  # a peer has 3 batches
    selected = []
    LLM._unsloth_ep_select_lora = staticmethod(selected.append)
    assert vu.generate_batches(LLM(), ["a", "b", "c"], lora_request = "adapter") == ["a", "b", "c"]
    assert calls == [["a", "b"], ["c"], []] and selected == ["adapter"]
    calls.clear()
    assert vu.generate_batches(LLM(), []) == []  # no prompts here: still joins the peer's 3 calls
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
    assert vu._expert_parallel_full_lora(model, state) is state  # not expert parallel: unchanged
    model.__dict__["_unsloth_ep"] = object()
    ep_native = types.ModuleType("unsloth.models.ep_native")
    ep_native.ep_rank_local_full_lora = lambda m, s: {"padded": True}
    saved = sys.modules.get("unsloth.models.ep_native")
    sys.modules["unsloth.models.ep_native"] = ep_native
    try:
        model.vllm_engine = types.SimpleNamespace()  # an engine with every expert (no expert parallel stamp)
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
    """A dummy batch (a peer still decodes) must not load warmup LoRAs or remove the resident adapters, and must map
    its tokens to the resident adapter so this rank's MoE LoRA kernels run that slot for the peer's tokens."""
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
    assert calls == ["warmup_and_remove_all", "forward"]  # vLLM's own dummy run
    calls.clear()
    before = list(vu.EP_DUMMY_BATCHES_KEEPING_LORA)
    vu._keep_loras_in_ep_dummy_batches(llm)
    vu._keep_loras_in_ep_dummy_batches(llm)  # idempotent
    worker.model_runner._set_active_loras((7, 7), (7, 7, 7), {"req"})  # a real batch on adapter 7
    calls.clear()
    worker.execute_dummy_batch()
    # every dummy token on the resident adapter 7, nothing requested (nothing loaded or evicted)
    assert calls == [("active", (7, 7), (7, 7, 7), set()), "forward"], calls
    assert vu.EP_DUMMY_BATCHES_KEEPING_LORA == [before[0] + 1, before[1] + 1]
    assert "maybe_dummy_run_with_lora" not in worker.model_runner.__dict__  # restored after the batch
    calls.clear()
    worker.model_runner._set_active_loras((0,), (0,), set())  # the last real batch ran without LoRA
    calls.clear()
    worker.execute_dummy_batch()
    assert calls == [("select", 0), "forward"], calls  # adapter 7 resident but unused: dummy tokens get none
    assert vu.EP_DUMMY_BATCHES_KEEPING_LORA == [before[0] + 2, before[1] + 1]
    added = []
    llm.llm_engine.add_lora = added.append
    llm._unsloth_ep_select_lora(types.SimpleNamespace(lora_int_id = 7))  # empty rank: the call's adapter
    calls.clear()
    worker.execute_dummy_batch()
    assert len(added) == 1 and calls == [("active", (7, 7), (7, 7, 7), set()), "forward"], calls
    calls.clear()
    worker.model_runner.lora_manager._adapter_manager.lora_index_to_id = [None]  # no adapter resident
    worker.execute_dummy_batch()
    assert calls == [("select", 0), "forward"], calls
    calls.clear()
    os.environ["UNSLOTH_EP_VLLM_KEEP_DUMMY_LORA"] = "0"  # the diagnostic switch: vLLM's own dummy run
    try:
        worker.execute_dummy_batch()
    finally:
        os.environ.pop("UNSLOTH_EP_VLLM_KEEP_DUMMY_LORA", None)
    assert calls == ["warmup_and_remove_all", "forward"], calls
