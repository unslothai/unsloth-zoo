# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""torch 2.10 - 2.13 cannot benchmark a combo kernel with a dynamic persistent reduction."""

import pytest
import torch._inductor.config as _inductor_config

_needs_options = pytest.mark.skipif(
    not all(hasattr(_inductor_config, k) for k in ("deterministic", "benchmark_combo_kernel")),
    reason = "torch lacks inductor config.deterministic / benchmark_combo_kernel",
)


def _wrapped(raise_with):
    from unsloth_zoo.temporary_patches.common import _wrap_speedup_by_combo_kernel
    calls = []

    def original(self, nodes):
        calls.append(nodes)
        if raise_with is not None:
            raise raise_with
        return True
    return _wrap_speedup_by_combo_kernel(original), calls


@_needs_options
def test_dynamic_reduction_group_is_skipped():
    import torch._inductor.config as config
    wrapped, calls = _wrapped(RuntimeError("Dynamic shape on reduction dimension is not supported"))
    with config.patch({"deterministic": False, "benchmark_combo_kernel": True}):
        assert wrapped(object(), ["a", "b"]) is False
    assert calls == [["a", "b"]]


@_needs_options
@pytest.mark.parametrize("torch_version", [(2, 13), (2, 14)])
def test_other_errors_still_raise(monkeypatch, torch_version):
    # With the benchmark off, torch 2.10 - 2.13 refuse these stand-ins before the except branch.
    import torch._inductor.config as config
    from unsloth_zoo.temporary_patches import common
    monkeypatch.setattr(common, "_torch_major_minor", lambda: torch_version)
    wrapped, calls = _wrapped(RuntimeError("some other Inductor failure"))
    with config.patch({"deterministic": False, "benchmark_combo_kernel": True}):
        with pytest.raises(RuntimeError, match = "some other Inductor failure"):
            wrapped(object(), ["a"])
    wrapped, calls_value = _wrapped(ValueError("Dynamic shape on reduction dimension is not supported"))
    with config.patch({"deterministic": False, "benchmark_combo_kernel": True}):
        with pytest.raises(ValueError):
            wrapped(object(), ["a"])
    assert calls == [["a"]] and calls_value == [["a"]]


@_needs_options
def test_benchmark_result_passes_through():
    import torch._inductor.config as config
    wrapped, calls = _wrapped(None)
    with config.patch({"deterministic": False, "benchmark_combo_kernel": True}):
        assert wrapped(object(), ["a"]) is True
    with config.patch({"deterministic": True, "benchmark_combo_kernel": True}):
        assert wrapped(object(), ["a"]) is False
    assert len(calls) == 1


def test_scheduler_is_patched_on_import():
    from unsloth_zoo.temporary_patches.common import combo_kernels_supported
    from torch._inductor.scheduler import Scheduler
    if not combo_kernels_supported():
        pytest.skip(reason = "combo kernels are off on this torch (combo_kernels_supported() is False)")
    assert getattr(Scheduler.speedup_by_combo_kernel, "_unsloth_dynamic_reduction_skip", False)


@_needs_options
def test_graph_state_restored_after_skip():
    # torch < 2.14 leaves copies of these on V.graph when benchmark codegen raises.
    import torch._inductor.config as config
    from torch._inductor.virtualized import V

    class Graph:
        removed_buffers = {"buf1"}
        inplaced_to_remove = {"buf2"}
    graph = Graph()
    saved = (graph.removed_buffers, graph.inplaced_to_remove)

    def original(self, nodes):
        graph.removed_buffers = set(graph.removed_buffers) | {"buf3"}
        graph.inplaced_to_remove = set(graph.inplaced_to_remove) | {"buf3"}
        raise RuntimeError("Dynamic shape on reduction dimension is not supported")
    from unsloth_zoo.temporary_patches.common import _wrap_speedup_by_combo_kernel
    with V.set_graph_handler(graph), config.patch({"deterministic": False, "benchmark_combo_kernel": True}):
        assert _wrap_speedup_by_combo_kernel(original)(object(), ["a", "b"]) is False
    assert graph.removed_buffers is saved[0] and graph.removed_buffers == {"buf1"}
    assert graph.inplaced_to_remove is saved[1] and graph.inplaced_to_remove == {"buf2"}


class _Node:
    def __init__(self, rnumel, reduction = True):
        self.group = ("cuda", (8, rnumel))
        self._reduction = reduction

    def is_reduction(self):
        return self._reduction


@_needs_options
def test_dynamic_reduction_kept_out_of_group_without_benchmark(monkeypatch):
    import sympy
    import torch._inductor.config as config
    from unsloth_zoo.temporary_patches import common
    monkeypatch.setattr(common, "_torch_major_minor", lambda: (2, 13))
    wrapped, calls = _wrapped(None)
    s = sympy.Symbol("s27", positive = True, integer = True)
    with config.patch({"deterministic": False, "benchmark_combo_kernel": False}):
        assert wrapped(object(), [_Node(sympy.Integer(64)), _Node(s + 1)]) is False
        assert wrapped(object(), [_Node(sympy.Integer(64)), _Node(s, reduction = False)]) is True
        assert wrapped(object(), [_Node(sympy.Integer(64)), _Node(sympy.Integer(16))]) is True
    assert len(calls) == 2
    monkeypatch.setattr(common, "_torch_major_minor", lambda: (2, 14))
    wrapped, calls = _wrapped(None)
    with config.patch({"deterministic": False, "benchmark_combo_kernel": False}):
        assert wrapped(object(), [_Node(sympy.Integer(64)), _Node(s + 1)]) is True


class _CardNode:
    def __init__(self, *device):
        self.device = device

    def get_device(self):
        import torch
        return torch.device(*self.device)

    def is_reduction(self):
        return False


@pytest.fixture
def current_card(monkeypatch):
    import torch
    current = [0]

    def exchange(index):
        before = current[0]
        if index >= 0: current[0] = index
        return before
    monkeypatch.setattr(torch.cuda, "_exchange_device", exchange)
    monkeypatch.setattr(torch.cuda, "_maybe_exchange_device", exchange)
    return current


@_needs_options
@pytest.mark.parametrize("benchmark, expected", [(True, [1, 0, 1, 1, 0, 0]), (False, [0] * 6)])
def test_a_group_is_timed_on_its_own_card(current_card, benchmark, expected):
    import torch._inductor.config as config
    from unsloth_zoo.temporary_patches.common import _wrap_speedup_by_combo_kernel
    timed_on = []
    wrapped = _wrap_speedup_by_combo_kernel(lambda self, nodes: timed_on.append(current_card[0]) or True)
    groups = [("cuda", 1), ("cuda", 0), ("cuda", 1), ("cuda", 1), ("cuda",), ("cpu",)]
    with config.patch({"deterministic": False, "benchmark_combo_kernel": benchmark}):
        for device in groups:
            assert wrapped(object(), nodes = [_CardNode(*device)]) is True
            assert current_card == [0]
    assert timed_on == expected


@_needs_options
@pytest.mark.parametrize("message", ["Dynamic shape on reduction dimension is not supported", "other failure"])
def test_current_card_comes_back_after_an_error(current_card, message):
    import torch._inductor.config as config
    wrapped, calls = _wrapped(RuntimeError(message))
    with config.patch({"deterministic": False, "benchmark_combo_kernel": True}):
        if message == "other failure":
            with pytest.raises(RuntimeError, match = message): wrapped(object(), [_CardNode("cuda", 1)])
        else:
            assert wrapped(object(), [_CardNode("cuda", 1)]) is False
    assert len(calls) == 1 and current_card == [0]
