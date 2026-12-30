# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""vLLM's process groups and workspaces belong to the process: they stay until its last engine is gone."""

import gc
import sys
import types
import weakref

import pytest

from unsloth_zoo import vllm_utils


@pytest.fixture
def vllm(monkeypatch):
    state = types.ModuleType("vllm.distributed.parallel_state")
    state.groups, state.closed = True, []

    def destroy_model_parallel():
        state.groups = False
        state.closed.append("groups")

    def destroy_distributed_environment():
        state.closed.append("world")

    def cleanup_dist_env_and_memory():
        state.destroy_model_parallel()
        state.destroy_distributed_environment()
        gc.collect()
        state.closed.append("memory")
    state.destroy_model_parallel, state.destroy_distributed_environment = destroy_model_parallel, destroy_distributed_environment

    class EngineCore:
        fails = False

        def __init__(self, fails_to_load = None, while_loading = None):
            state.groups = workspace.ready = True
            if while_loading is not None: while_loading()
            if fails_to_load is not None:
                workspace.reset_workspace_manager()   # vLLM 0.35 shuts the executor of a failed load down
                state.destroy_model_parallel()
                raise fails_to_load
            self.answer()

        def answer(self):
            assert state.groups, "pipeline model parallel group is not initialized"
            assert workspace.ready, "WorkspaceManager not initialized"
            return "right"

        def shutdown(self):
            workspace.reset_workspace_manager()   # the worker
            state.destroy_model_parallel()   # the executor
            if self.fails: raise RuntimeError("stopped")
            cleanup_dist_env_and_memory()

    workspace, worker = types.ModuleType("vllm.v1.worker.workspace"), types.ModuleType("vllm.v1.worker")
    workspace.reset_workspace_manager = lambda: setattr(workspace, "ready", False)
    worker.workspace = workspace
    core = types.ModuleType("vllm.v1.engine.core")
    core.EngineCore = EngineCore
    distributed = types.ModuleType("vllm.distributed")
    distributed.parallel_state = state
    for name, module in {
        "vllm": types.ModuleType("vllm"), "vllm.v1": types.ModuleType("vllm.v1"),
        "vllm.v1.worker": worker, "vllm.v1.worker.workspace": workspace,
        "vllm.v1.engine": types.ModuleType("vllm.v1.engine"), "vllm.v1.engine.core": core,
        "vllm.distributed": distributed, "vllm.distributed.parallel_state": state, "ray": None,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(vllm_utils, "_LIVE_VLLM_ENGINES", weakref.WeakSet())
    monkeypatch.setattr(vllm_utils, "_device_empty_cache", lambda: None)
    monkeypatch.setattr(vllm_utils.torch.distributed, "destroy_process_group", lambda: state.closed.append("torch"))
    vllm_utils.patch_vllm_shared_process_groups()
    vllm_utils.patch_vllm_shared_process_groups()   # runs for every load
    return types.SimpleNamespace(state = state, workspace = workspace, Engine = EngineCore)


def _llm(core):
    engine = types.SimpleNamespace(engine_core = types.SimpleNamespace(engine_core = core), model_executor = object())
    return types.SimpleNamespace(llm_engine = engine)


@pytest.mark.parametrize("gone", [0, 1])
def test_the_other_engine_answers_after_one_is_shut_down(vllm, gone):
    engines = [vllm.Engine(), vllm.Engine()]
    engines[gone].shutdown()
    assert engines[1 - gone].answer() == "right"
    assert vllm.state.closed == ["memory"]
    engines[gone].shutdown()   # its finalizer may run it again
    third = vllm.Engine()
    engines[1 - gone].shutdown()
    assert third.answer() == "right"
    third.shutdown()
    assert vllm.state.closed[-4:] == ["groups", "groups", "world", "memory"]
    assert not vllm.state.groups and not vllm.workspace.ready


def test_an_engine_that_is_only_dropped_does_not_count(vllm):
    first, second = vllm.Engine(), vllm.Engine()
    del second
    gc.collect()
    first.shutdown()
    assert not vllm.state.groups


def test_an_old_engine_that_goes_while_a_new_one_loads(vllm):
    first = vllm.Engine()
    assert vllm.Engine(while_loading = first.shutdown).answer() == "right"


def test_a_shutdown_that_fails_and_a_load_that_fails(vllm):
    first, second = vllm.Engine(), vllm.Engine()
    second.fails = True
    with pytest.raises(RuntimeError, match = "stopped"): second.shutdown()
    with pytest.raises(RuntimeError, match = "out of memory"): vllm.Engine(RuntimeError("out of memory"))
    assert first.answer() == "right"
    # Asked for by the user, not by an engine's shutdown.
    vllm.state.destroy_model_parallel()
    assert not vllm.state.groups


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_a_load_that_fails_and_is_tried_again(vllm, error):
    with pytest.raises(error): vllm.Engine(error())
    assert vllm.state.closed == ["groups"] and not vllm.workspace.ready   # what vLLM does itself
    engine = vllm.Engine()
    engine.shutdown()
    assert vllm.state.closed == ["groups", "groups", "groups", "world", "memory"]


def test_a_load_that_fails_after_the_other_engine_went(vllm):
    first = vllm.Engine()
    with pytest.raises(RuntimeError): vllm.Engine(RuntimeError(), while_loading = first.shutdown)
    assert not vllm.state.groups and not vllm.workspace.ready


@pytest.fixture
def frozen_heap():
    yield gc.freeze
    gc.unfreeze()


def test_a_dropped_engine_in_a_frozen_cycle_does_not_count(vllm, frozen_heap):
    """vLLM freezes the heap after each load, which hides a dropped engine from the garbage collector."""
    dropped, last = vllm.Engine(), vllm.Engine()
    dropped.itself = dropped
    frozen_heap()
    del dropped
    vllm_utils.delete_vllm(_llm(last))
    assert vllm.state.closed == ["groups", "world", "torch"]


def test_the_shutdown_that_finds_a_dropped_engine_closes_the_groups(vllm):
    dropped, last = vllm.Engine(), vllm.Engine()
    dropped.itself = dropped
    del dropped
    last.shutdown()   # vLLM collects garbage in it
    assert not vllm.state.groups and not vllm.workspace.ready


def test_delete_vllm_closes_the_groups_with_the_last_engine(vllm):
    first, second = _llm(vllm.Engine()), _llm(vllm.Engine())
    assert vllm_utils.delete_vllm(second) is None
    assert first.llm_engine.engine_core.engine_core.answer() == "right" and vllm.state.closed == []
    vllm_utils.delete_vllm()   # what an Unsloth without its own engine calls
    assert first.llm_engine.engine_core.engine_core.answer() == "right" and vllm.state.closed == []
    vllm_utils.delete_vllm(first)
    assert vllm.state.closed == ["groups", "world", "torch"]


def test_delete_vllm_of_an_engine_without_a_core_in_this_process(vllm):
    llm = types.SimpleNamespace(llm_engine = types.SimpleNamespace(model_executor = object()))
    vllm_utils.delete_vllm(llm)
    assert vllm.state.closed == ["groups", "world", "torch"] and not hasattr(llm.llm_engine, "model_executor")


def test_an_unknown_vllm_loads_as_before(monkeypatch):
    for name in ("vllm", "vllm.distributed", "vllm.v1", "vllm.v1.engine", "vllm.v1.engine.core"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    vllm_utils.patch_vllm_shared_process_groups()


def test_vllm_0_11_whose_engines_close_nothing(monkeypatch):
    """No workspace module, and only delete_vllm closes the groups."""
    closed, stopped = [], []

    class EngineCore:
        def shutdown(self): stopped.append(self)
    for name in ("vllm", "vllm.distributed", "vllm.distributed.parallel_state", "vllm.v1", "vllm.v1.worker",
                 "vllm.v1.engine", "vllm.v1.engine.core"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.delitem(sys.modules, "vllm.v1.worker.workspace", raising = False)
    monkeypatch.setitem(sys.modules, "ray", None)
    state = sys.modules["vllm.distributed.parallel_state"]
    sys.modules["vllm.distributed"].parallel_state = state
    state.destroy_model_parallel = lambda: closed.append("groups")
    state.destroy_distributed_environment = lambda: closed.append("world")
    sys.modules["vllm.v1.engine.core"].EngineCore = EngineCore
    monkeypatch.setattr(vllm_utils, "_LIVE_VLLM_ENGINES", weakref.WeakSet())
    monkeypatch.setattr(vllm_utils, "_device_empty_cache", lambda: None)
    monkeypatch.setattr(vllm_utils.torch.distributed, "destroy_process_group", lambda: closed.append("torch"))
    vllm_utils.patch_vllm_shared_process_groups()

    first, second = EngineCore(), EngineCore()
    vllm_utils.delete_vllm(_llm(second))
    second.shutdown()
    assert closed == []
    vllm_utils.delete_vllm(_llm(first))
    assert closed == ["groups", "world", "torch"] and stopped == [second]
