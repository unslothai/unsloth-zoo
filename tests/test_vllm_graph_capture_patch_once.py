# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""patch_vllm() runs on every fast_inference load: its wrappers must not nest per load."""

import gc
import sys
import types

import pytest

from unsloth_zoo import vllm_utils


def _fake_vllm(monkeypatch, version):
    captures = []

    class GPUModelRunner:
        def capture_model(self, *args, **kwargs):
            captures.append(gc.collect)
            return "captured"

    class GPUModelRunnerBase:
        def capture_model(self, *args, **kwargs):
            captures.append(gc.collect)
            return "captured_v0"

    logger = types.SimpleNamespace(info = lambda *args, **kwargs: None)
    modules = {
        "vllm": types.SimpleNamespace(__version__ = version),
        "vllm.v1": types.ModuleType("vllm.v1"),
        "vllm.v1.worker": types.ModuleType("vllm.v1.worker"),
        "vllm.v1.worker.gpu_model_runner": types.SimpleNamespace(
            GPUModelRunner = GPUModelRunner, logger = logger,
        ),
        "vllm.worker": types.ModuleType("vllm.worker"),
        "vllm.worker.model_runner": types.SimpleNamespace(
            GPUModelRunnerBase = GPUModelRunnerBase, logger = logger,
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    collects = []
    monkeypatch.setattr(vllm_utils, "collect_garbage", lambda *args, **kwargs: collects.append(kwargs))
    return GPUModelRunner, GPUModelRunnerBase, captures, collects


@pytest.mark.parametrize("version", ["0.11.2", "0.10.2"])
def test_repeated_patch_wraps_capture_once(monkeypatch, version):
    v1, v0, captures, collects = _fake_vllm(monkeypatch, version)
    runners = [v1] + ([v0] if version.startswith("0.10") else [])
    vllm_utils.patch_vllm_graph_capture()
    installed = [runner.capture_model for runner in runners]
    for _ in range(3):
        vllm_utils.patch_vllm_graph_capture()
    assert [runner.capture_model for runner in runners] == installed

    for runner in runners:
        captures.clear()
        collects.clear()
        result = runner().capture_model()
        assert result in ("captured", "captured_v0")
        assert captures and captures[0] is not gc.collect
        assert gc.collect.__name__ == "collect"
        assert len(collects) == 1


def test_capture_replaced_after_patch_is_wrapped_again(monkeypatch):
    v1, _, captures, collects = _fake_vllm(monkeypatch, "0.11.2")
    vllm_utils.patch_vllm_graph_capture()

    def replaced(self):
        captures.append(gc.collect)
        return "replaced"

    v1.capture_model = replaced
    vllm_utils.patch_vllm_graph_capture()
    assert v1.capture_model is not replaced
    assert v1().capture_model() == "replaced"
    assert len(collects) == 1


def test_repeated_sleep_mode_patch_wraps_generate_once(monkeypatch):
    wakes = []

    class _Engine:
        def generate(self, *args, **kwargs):
            return "generated"

        def wake_up(self):
            wakes.append(1)

    engine_config = types.SimpleNamespace(
        model_config = types.SimpleNamespace(enable_sleep_mode = True),
    )
    LLM = type("LLM", (_Engine,), {"llm_engine": types.SimpleNamespace(vllm_config = engine_config)})
    AsyncLLMEngine = type("AsyncLLMEngine", (_Engine,), {"vllm_config": engine_config})
    MemAllocator = type("CuMemAllocator", (), {})
    def stub(*args, **kwargs): return None
    # Stub the whole package chain, or the import fails with "No module named 'vllm'" without vLLM.
    vllm_pkg = types.ModuleType("vllm")
    allocator_pkg = types.ModuleType("vllm.device_allocator")
    cumem = types.ModuleType("vllm.device_allocator.cumem")
    cumem.__dict__.update(
        CuMemAllocator = MemAllocator, AllocationData = object,
        unmap_and_release = stub, create_and_map = stub, libcudart = None,
    )
    vllm_pkg.device_allocator, allocator_pkg.cumem = allocator_pkg, cumem
    monkeypatch.setitem(sys.modules, "vllm", vllm_pkg)
    monkeypatch.setitem(sys.modules, "vllm.device_allocator", allocator_pkg)
    monkeypatch.setitem(sys.modules, "vllm.device_allocator.cumem", cumem)
    monkeypatch.setitem(sys.modules, "vllm.utils", types.SimpleNamespace(is_pin_memory_available = stub))
    monkeypatch.setattr(vllm_utils, "DEVICE_TYPE", "cuda")
    monkeypatch.setattr(
        vllm_utils, "vllm", types.SimpleNamespace(LLM = LLM, AsyncLLMEngine = AsyncLLMEngine), raising = False,
    )

    vllm_utils.patch_vllm_enable_sleep_mode()
    installed = (LLM.generate, AsyncLLMEngine.generate)
    for _ in range(3):
        vllm_utils.patch_vllm_enable_sleep_mode()
    assert (LLM.generate, AsyncLLMEngine.generate) == installed
    for cls in (LLM, AsyncLLMEngine):
        wakes.clear()
        assert cls().generate() == "generated"
        assert len(wakes) == 1


def _fake_vllm_v2_only(monkeypatch, with_v2 = True):
    import importlib.machinery
    import importlib.util

    class GPUModelRunner:
        def capture_model(self, *args, **kwargs):
            return "captured_v2"

    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__spec__ = importlib.machinery.ModuleSpec(name, None)
        m.__dict__.update(attrs)
        return m

    modules = {
        "vllm": types.SimpleNamespace(__version__ = "0.35.0"),
        "vllm.v1": module("vllm.v1"),
        "vllm.v1.worker": module("vllm.v1.worker"),
        "vllm.v1.worker.gpu_model_runner": None,
    }
    if with_v2:
        modules["vllm.v1.worker.gpu"] = module("vllm.v1.worker.gpu")
        modules["vllm.v1.worker.gpu.model_runner"] = module(
            "vllm.v1.worker.gpu.model_runner", GPUModelRunner = GPUModelRunner,
            logger = types.SimpleNamespace(info = lambda *args, **kwargs: None),
        )
    else:
        modules["vllm.v1.worker.gpu"] = modules["vllm.v1.worker.gpu.model_runner"] = None
    for name, value in modules.items():
        monkeypatch.setitem(sys.modules, name, value)
    # Where the installed vLLM cannot start, Unsloth's find_spec hides every vllm name, these fakes too.
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, package = None: getattr(modules.get(name), "__spec__", None),
    )
    return GPUModelRunner


def test_runner_v2_only_is_patched_without_v1_warning(monkeypatch, capsys):
    v2 = _fake_vllm_v2_only(monkeypatch)
    vllm_utils.patch_vllm_graph_capture()
    out = capsys.readouterr().out
    assert getattr(v2.capture_model, "_unsloth_graph_capture", False), out
    assert v2().capture_model() == "captured_v2"
    assert "Could not patch" not in out


def test_missing_v1_without_v2_still_warns(monkeypatch, capsys):
    _fake_vllm_v2_only(monkeypatch, with_v2 = False)
    vllm_utils.patch_vllm_graph_capture()
    assert "Could not patch vLLM V1 graph capture" in capsys.readouterr().out
