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

"""torch 2.10 - 2.13 raise "Dynamic shape on reduction dimension is not supported" benchmarking a combo kernel with a
dynamic persistent reduction (DeepSeek-V4.1 pipeline stage backward); Unsloth skips that group."""

import pytest
import torch._inductor.config as _inductor_config

# torch < 2.5 has neither option (the declared floor is 2.4); combo kernels are off there anyway.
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
    # Pinned on both sides of the 2.14 cut and with the benchmark on: with it off, torch 2.10 - 2.13 refuse a group
    # whose nodes can't be read (these stand-ins) before the original runs, so nothing would reach the except branch.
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
    # torch < 2.14 leaves its throwaway copies of these on V.graph when the benchmark codegen raises.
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
