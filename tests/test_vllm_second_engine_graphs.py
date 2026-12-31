# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import importlib.machinery
import importlib.util
import sys
import types
import weakref

import pytest

from unsloth_zoo import vllm_utils


def _wrapper(attribute):
    class Wrapper:
        _all_instances = weakref.WeakSet()

        def __init__(self, compilation_config, runnable = None):
            self.runnable, self.compilation_config = runnable, compilation_config
            setattr(self, attribute, {})
            type(self)._all_instances.add(self)

        def __getattr__(self, key):
            return getattr(self.__dict__["runnable"], key)

        def run(self, size):
            entries = getattr(self, attribute)
            if size not in entries:
                entries[size] = f"graph {size}"
                return "nothing computed"
            return "right"

        @classmethod
        def clear_all_graphs(cls):
            for instance in list(cls._all_instances): getattr(instance, attribute).clear()

    return Wrapper


def _module(name, **attrs):
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None)
    module.__dict__.update(attrs)
    return module


def _fake_vllm(monkeypatch, runner):
    Piecewise, Breakable = _wrapper("concrete_cudagraph_entries"), _wrapper("entries")

    class GPUModelRunner:
        fails = False

        def __init__(self):
            self.compilation_config = types.SimpleNamespace(static_forward_context = {"layers.0": object()})
            self.graphs = [cls(self.compilation_config) for cls in (Piecewise, Breakable)]

        def profile_cudagraph_memory(self):
            for graph in self.graphs: graph.run(64)
            try:
                if self.fails: raise RuntimeError("out of memory")
                return 1234
            finally:
                Piecewise.clear_all_graphs()
                Breakable.clear_all_graphs()

        def capture_model(self, *args, **kwargs):
            for graph in self.graphs:
                for size in (32, 64): graph.run(size)
            return "captured"

        def start(self):
            self.estimate = self.profile_cudagraph_memory()
            self.after_estimate = self.captured()
            self.capture_model()
            return self

        def captured(self):
            return [len(vars(g).get("entries", vars(g).get("concrete_cudagraph_entries"))) for g in self.graphs]

        def shutdown(self):
            self.compilation_config.static_forward_context.clear()

        def answer(self, size = 32):
            return [graph.run(size) for graph in self.graphs]

    logger = types.SimpleNamespace(info = lambda *args, **kwargs: None)
    v1, v2 = "vllm.v1.worker.gpu_model_runner", "vllm.v1.worker.gpu.model_runner"
    modules = {
        "vllm": types.SimpleNamespace(__version__ = "0.36.0"),
        "vllm.v1": _module("vllm.v1"),
        "vllm.v1.worker": _module("vllm.v1.worker"),
        "vllm.v1.worker.gpu": _module("vllm.v1.worker.gpu") if runner == "v2" else None,
        v1: None, v2: None,
        "vllm.compilation": _module("vllm.compilation"),
        "vllm.compilation.cuda_graph": _module("vllm.compilation.cuda_graph", CUDAGraphWrapper = Piecewise),
        "vllm.compilation.breakable_cudagraph": _module(
            "vllm.compilation.breakable_cudagraph", BreakableCUDAGraphWrapper = Breakable,
        ),
    }
    name = v2 if runner == "v2" else v1
    modules[name] = _module(name, GPUModelRunner = GPUModelRunner, logger = logger)
    for key, value in modules.items(): monkeypatch.setitem(sys.modules, key, value)
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, package = None: getattr(modules.get(name), "__spec__", None),
    )
    monkeypatch.setattr(vllm_utils, "collect_garbage", lambda *args, **kwargs: None)
    return GPUModelRunner


@pytest.mark.parametrize("runner", ["v1", "v2"])
def test_first_engine_still_answers_after_a_second_one_starts(monkeypatch, runner):
    Runner = _fake_vllm(monkeypatch, runner)
    vllm_utils.patch_vllm_graph_capture()
    first = Runner().start()
    assert first.answer() == ["right", "right"]
    vllm_utils.patch_vllm_graph_capture()
    second = Runner().start()
    assert first.answer() == ["right", "right"]
    assert second.answer() == ["right", "right"]
    third = Runner().start()
    assert first.answer(64) == second.answer(64) == third.answer(64) == ["right", "right"]


def test_the_estimate_and_the_new_engines_own_trial_graphs_are_as_before(monkeypatch):
    Runner = _fake_vllm(monkeypatch, "v2")
    vllm_utils.patch_vllm_graph_capture()
    first, second = Runner().start(), Runner().start()
    for engine in (first, second):
        assert engine.estimate == 1234
        # Trial graphs point at the trial cache: vLLM must still drop them.
        assert engine.after_estimate == [0, 0]


def test_first_engine_survives_a_second_one_that_does_not_fit(monkeypatch):
    Runner = _fake_vllm(monkeypatch, "v2")
    vllm_utils.patch_vllm_graph_capture()
    first = Runner().start()
    second = Runner()
    second.fails = True
    with pytest.raises(RuntimeError, match = "out of memory"): second.start()
    assert first.answer() == ["right", "right"]


def test_a_shut_down_engine_that_is_still_referenced_gets_no_graphs_back(monkeypatch):
    Runner = _fake_vllm(monkeypatch, "v2")
    vllm_utils.patch_vllm_graph_capture()
    first, second = Runner().start(), Runner().start()
    first.shutdown()
    Runner().start()
    assert first.captured() == [0, 0]
    assert second.captured() == [2, 2]


def test_the_estimate_is_wrapped_once(monkeypatch):
    Runner = _fake_vllm(monkeypatch, "v2")
    vllm_utils.patch_vllm_graph_capture()
    installed = Runner.profile_cudagraph_memory
    vllm_utils.patch_vllm_graph_capture()
    assert Runner.profile_cudagraph_memory is installed
