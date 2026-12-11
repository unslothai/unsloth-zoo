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

import types

import pytest
import torch

import unsloth_zoo.temporary_patches.moe_utils as M

_OOM = getattr(torch, "OutOfMemoryError", None) or torch.cuda.OutOfMemoryError
_KIND = ("cuda", ("simulated foreign GPU", 8, 9, None))
_CPU = torch.device("cpu")


def _traceable_grouped_mm(x, w, offs):
    groups = (torch.arange(x.shape[0], device = x.device)[:, None] >= offs[None, :]).sum(dim = 1)
    return torch.bmm(x.unsqueeze(1), w[groups]).squeeze(1)


_REAL_RUNS_ON = M._grouped_mm_runs_on


@pytest.fixture
def flaky(monkeypatch):
    state = {"fail": 0, "exc": None, "eager_calls": 0, "pass_first": 0, "view_probes": 0, "view_oom": 0}

    def grouped_mm(x, w, offs = None):
        if not torch.compiler.is_compiling():
            state["eager_calls"] += 1
            if state["pass_first"] > 0:
                state["pass_first"] -= 1
            elif state["fail"] > 0:
                state["fail"] -= 1
                raise state["exc"]
        return _traceable_grouped_mm(x, w, offs)

    real_view_probe = M._transposed_view_probe

    def view_probe(device):
        state["view_probes"] += 1
        if state["view_oom"] > 0:
            state["view_oom"] -= 1
            return None
        return real_view_probe(device)

    monkeypatch.setattr(M, "_transposed_view_probe", view_probe)

    monkeypatch.setattr(torch, "_grouped_mm", grouped_mm, raising = False)
    monkeypatch.setattr(M, "_TORCH_GROUPED_MM_AVAILABLE", True)
    monkeypatch.setattr(M, "_TORCH_GROUPED_MM_SUPPORTED", None)
    monkeypatch.setattr(M, "_TORCH_GROUPED_MM_SUPPORTED_BY_KIND", {})
    monkeypatch.setattr(M, "_TRANSPOSED_VIEW_GROUPED_MM_SAFE", None)
    monkeypatch.setattr(M, "_TRANSPOSED_VIEW_SAFE_BY_KIND", {})
    monkeypatch.setattr(M, "_GROUPED_MM_HOME", None, raising = False)
    monkeypatch.setattr(M, "_grouped_mm_home", lambda: _CPU)
    monkeypatch.setattr(M, "_grouped_mm_probe_device", lambda: _CPU)
    monkeypatch.setattr(M, "_grouped_mm_survives_out_of_process", lambda device: True)
    monkeypatch.setattr(M, "_grouped_mm_runs_on", lambda device: True)
    monkeypatch.setattr(M, "_native_backward_pad", lambda inputs, weight: 0)
    monkeypatch.setattr(M, "_count_grouped_mm_sync", lambda *args, **kwargs: None)

    def arm(fail, exc = None):
        state["fail"], state["exc"] = fail, exc if exc is not None else _OOM("CUDA out of memory. Tried to allocate 2 MiB")
    state["arm"] = arm
    yield state
    # Dynamo caches its rule for the stand-in torch._grouped_mm: rebuild that map now, with the real op restored, so later
    # tests trace the native op (torch 2.9). Rebuilt lazily instead, it would capture whatever the next fixture mocks.
    monkeypatch.undo()
    torch._dynamo.reset()
    from torch._dynamo import trace_rules
    rule_map = getattr(trace_rules, "get_torch_obj_rule_map", None)
    if callable(getattr(rule_map, "cache_clear", None)):
        rule_map.cache_clear()
        rule_map()


def _compiled_block(fullgraph):
    torch._dynamo.reset()
    copies = []

    def backend(gm, example_inputs):
        copies.append(sum(node.op == "call_method" and node.target == "contiguous" for node in gm.graph.nodes))
        return gm.forward

    def block(x, w, offs):
        return M._grouped_mm_native(x + 1, w, offs) * 2

    return torch.compile(block, backend = backend, fullgraph = fullgraph), copies


def _inputs(rows):
    gen = torch.Generator().manual_seed(rows)
    x = torch.randn(rows, 8, generator = gen, requires_grad = True)
    w = torch.randn(4, 16, 8, generator = gen).transpose(-2, -1).requires_grad_(True)
    offs = torch.arange(1, 5, dtype = torch.int32) * (rows // 4)
    return x, w, offs


def _check(compiled, rows):
    x, w, offs = _inputs(rows)
    out = compiled(x, w, offs)
    ref = _traceable_grouped_mm(x + 1, w.contiguous(), offs) * 2
    torch.testing.assert_close(out, ref)
    grad = torch.randn_like(out)
    for got, want in zip(torch.autograd.grad(out, (x, w), grad), torch.autograd.grad(ref, (x, w), grad)):
        torch.testing.assert_close(got, want)


@pytest.mark.parametrize("fullgraph", [True, False])
def test_home_view_probe_oom_never_graph_breaks(flaky, monkeypatch, fullgraph):
    from torch._dynamo.utils import counters
    monkeypatch.setattr(M, "_GROUPED_MM_HOMOGENEOUS", True)
    flaky["arm"](1)
    assert M._probe_torch_grouped_mm_supported() is True
    assert M._TRANSPOSED_VIEW_GROUPED_MM_SAFE is None
    compiled, copies = _compiled_block(fullgraph)
    counters.clear()
    probes = flaky["view_probes"]
    for rows in (12, 20, 28):
        _check(compiled, rows)
    assert not counters["graph_break"], dict(counters["graph_break"])
    assert flaky["view_probes"] == probes + 1, flaky["view_probes"] - probes
    assert M._TRANSPOSED_VIEW_GROUPED_MM_SAFE is True and copies and not any(copies), copies
    graphs = len(copies)
    for rows in (12, 28):
        _check(compiled, rows)
    assert len(copies) == graphs, ("the verdict latched during the trace recompiled the caller", copies)


def test_home_view_reprobe_in_trace_compiles_once(flaky, monkeypatch):
    monkeypatch.setattr(M, "_GROUPED_MM_HOMOGENEOUS", True)
    flaky["arm"](1)
    assert M._probe_torch_grouped_mm_supported() is True
    compiled, copies = _compiled_block(True)
    for _ in range(3):
        _check(compiled, 12)
    assert copies == [0], copies


@pytest.mark.parametrize("fullgraph", [True, False])
def test_trace_reprobe_still_out_of_memory_copies_without_device_guard(flaky, monkeypatch, fullgraph):
    from torch._dynamo.utils import counters
    monkeypatch.setattr(M, "_GROUPED_MM_HOMOGENEOUS", True)
    current = {"index": 0}
    monkeypatch.setattr(M, "_grouped_mm_probe_device", lambda: torch.device("cpu", current["index"]))
    flaky["view_oom"] = 2
    assert M._probe_torch_grouped_mm_supported() is True
    assert M._TRANSPOSED_VIEW_GROUPED_MM_SAFE is None
    compiled, copies = _compiled_block(fullgraph)
    counters.clear()
    _check(compiled, 12)
    assert copies == [1], copies
    assert M._TRANSPOSED_VIEW_GROUPED_MM_SAFE is None
    current["index"] = 1
    _check(compiled, 12)
    assert copies == [1], ("a current-device switch recompiled the copy graph", copies)
    assert not counters["graph_break"], dict(counters["graph_break"])
    assert M._transposed_view_grouped_mm_is_safe() is True
    _check(compiled, 12)
    assert copies[-1] == 0, copies


def test_training_probe_cublas_alloc_failure_is_no_verdict(flaky):
    alloc = RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`")
    flaky["arm"](1, alloc)
    assert M._grouped_mm_trains_on(_CPU) is M._PROBE_OUT_OF_MEMORY   # distinct from None (it trains)
    assert flaky["fail"] == 0, "the training-shaped probe never ran"
    flaky["arm"](1, alloc)
    flaky["pass_first"] = 1
    # The gradients were never checked: no verdict (None), never a pass, and no refusal either.
    assert _REAL_RUNS_ON(_CPU) is None
    assert M._GROUPED_MM_LAST_REFUSAL[0] is None
    assert _REAL_RUNS_ON(_CPU) is True


@pytest.mark.parametrize("exc", [None, RuntimeError("HIPBLAS_STATUS_ALLOC_FAILED when calling `hipblasCreate(handle)`")])
def test_training_probe_out_of_memory_defers_support(flaky, monkeypatch, exc):
    monkeypatch.setattr(M, "_grouped_mm_runs_on", _REAL_RUNS_ON)
    monkeypatch.setattr(M, "_GROUPED_MM_SUPPORT_DEFERRED", [False], raising = False)
    flaky["arm"](1, exc)
    flaky["pass_first"] = 1   # the single-expert smoke call passes; the training-shaped probe runs out of memory
    assert M._probe_torch_grouped_mm_supported() is False
    assert M._TORCH_GROUPED_MM_SUPPORTED is None, "an out-of-memory training probe latched support"
    assert M._probe_torch_grouped_mm_supported() is True


def test_backend_not_cached_while_support_probe_is_out_of_memory(flaky, monkeypatch):
    monkeypatch.setattr(M, "_grouped_mm_runs_on", _REAL_RUNS_ON)
    monkeypatch.setattr(M, "_SELECTED_MOE_BACKEND", None)
    monkeypatch.setattr(M, "_GROUPED_MM_SUPPORT_DEFERRED", [False], raising = False)
    monkeypatch.delenv("UNSLOTH_MOE_BACKEND", raising = False)
    for name, value in (("_unsloth_importing", False), ("_rocm_arch_prefers_unsloth_triton", False),
                        ("_select_grouped_mm_on_triton", False), ("_check_grouped_gemm_available", False),
                        ("apply_cublaslt_grouped_gemm_preference", False)):
        monkeypatch.setattr(M, name, lambda *args, _value = value, **kwargs: _value)
    flaky["arm"](1)
    assert M.select_moe_backend() == "native_torch"
    assert M._TORCH_GROUPED_MM_SUPPORTED is None
    assert M.select_moe_backend() == "grouped_mm", "an out-of-memory probe cached the fallback backend"
    assert M._SELECTED_MOE_BACKEND == "grouped_mm"


def _deferred_selector(flaky, monkeypatch):
    monkeypatch.setattr(M, "_grouped_mm_runs_on", _REAL_RUNS_ON)
    monkeypatch.setattr(M, "_SELECTED_MOE_BACKEND", None)
    monkeypatch.setattr(M, "_GROUPED_MM_SUPPORT_DEFERRED", [False], raising = False)
    monkeypatch.setattr(M, "_PROVISIONAL_MOE_BACKEND", [None], raising = False)
    monkeypatch.delenv("UNSLOTH_MOE_BACKEND", raising = False)
    for name, value in (("_unsloth_importing", False), ("_rocm_arch_prefers_unsloth_triton", False),
                        ("_select_grouped_mm_on_triton", False), ("_check_grouped_gemm_available", False),
                        ("apply_cublaslt_grouped_gemm_preference", False)):
        monkeypatch.setattr(M, name, lambda *args, _value = value, **kwargs: _value)
    flaky["arm"](1)


def _compiled_selector(fullgraph):
    from torch._dynamo.utils import counters
    torch._dynamo.reset()
    counters.clear()
    graphs = []

    def backend(gm, example_inputs):
        graphs.append(gm)
        return gm.forward

    def route(x):
        return x * 2 if M.select_moe_backend() == "grouped_mm" else x * 3

    return torch.compile(route, backend = backend, fullgraph = fullgraph), graphs, counters


@pytest.mark.parametrize("fullgraph", [True, False])
def test_compiled_forward_after_deferred_support_never_probes(flaky, monkeypatch, fullgraph):
    _deferred_selector(flaky, monkeypatch)
    assert M.select_moe_backend() == "native_torch"   # the last eager warm-up: support deferred by an OOM
    compiled, graphs, counters = _compiled_selector(fullgraph)
    calls = flaky["eager_calls"]
    x = torch.ones(4)
    assert torch.equal(compiled(x), x * 3)   # the eager fallback, no probe in the trace
    assert flaky["eager_calls"] == calls and not counters["graph_break"], dict(counters["graph_break"])
    assert M.select_moe_backend() == "grouped_mm"   # an eager call re-probes and caches
    assert torch.equal(compiled(x), x * 2)


@pytest.mark.parametrize("fullgraph", [True, False])
def test_deferred_support_check_is_traceable(flaky, monkeypatch, fullgraph):
    from torch._dynamo.utils import counters
    _deferred_selector(flaky, monkeypatch)
    assert M._check_torch_grouped_mm_supported() is False and M._TORCH_GROUPED_MM_SUPPORTED is None
    torch._dynamo.reset()
    counters.clear()
    calls = flaky["eager_calls"]
    compiled = torch.compile(lambda x: x * 2 if M._check_torch_grouped_mm_supported() else x * 3,
                             backend = "eager", fullgraph = fullgraph)
    x = torch.ones(4)
    assert torch.equal(compiled(x), x * 3)
    assert flaky["eager_calls"] == calls and not counters["graph_break"], dict(counters["graph_break"])


def test_strict_export_never_runs_the_view_probe(flaky, monkeypatch):
    if not isinstance(getattr(torch.compiler, "_is_exporting_flag", None), bool):
        pytest.skip("this torch has no export flag to read")
    monkeypatch.setattr(M, "_GROUPED_MM_HOMOGENEOUS", True)
    flaky["arm"](1)
    assert M._probe_torch_grouped_mm_supported() is True and M._TRANSPOSED_VIEW_GROUPED_MM_SAFE is None
    probes = flaky["view_probes"]

    class Block(torch.nn.Module):
        def forward(self, x, w, offs):
            return M._grouped_mm_native(x, w, offs)

    x, w, offs = _inputs(12)
    torch._dynamo.reset()
    torch.export.export(Block(), (x.detach(), w.detach(), offs), strict = True)
    assert flaky["view_probes"] == probes and M._TRANSPOSED_VIEW_GROUPED_MM_SAFE is None


def test_trace_view_probe_skips_a_capture_on_the_probed_card(flaky, monkeypatch):
    import contextlib
    current = {"index": 1}

    @contextlib.contextmanager
    def device(index):
        saved, current["index"] = current["index"], getattr(index, "index", index)
        try:
            yield
        finally:
            current["index"] = saved

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device", device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: current["index"] == 0)
    monkeypatch.setattr(M, "_GROUPED_MM_HOME", ("cuda", 0), raising = False)
    monkeypatch.setattr(M, "_TORCH_GROUPED_MM_SUPPORTED", True)
    probes = flaky["view_probes"]
    # cuda:1 is current while cuda:0, where the probe runs and syncs, is capturing.
    assert M._view_verdict_at_trace() is False
    assert flaky["view_probes"] == probes and M._TRANSPOSED_VIEW_GROUPED_MM_SAFE is None


def test_cold_trace_still_probes_eagerly(flaky, monkeypatch):
    monkeypatch.setattr(M, "_GROUPED_MM_HOMOGENEOUS", True)
    compiled, copies = _compiled_block(False)
    _check(compiled, 12)
    assert M._TRANSPOSED_VIEW_GROUPED_MM_SAFE is True


@pytest.fixture
def foreign(flaky, monkeypatch):
    monkeypatch.setattr(M, "_GROUPED_MM_HOMOGENEOUS", False)
    monkeypatch.setattr(M, "_grouped_mm_foreign_kind", lambda device: _KIND if device is not None else None)
    monkeypatch.setattr(M, "_grouped_mm_traced_kind", lambda device: _KIND)
    real_probe = M._transposed_view_probe
    monkeypatch.setattr(M, "_transposed_view_probe", lambda device: real_probe(_CPU))   # the foreign card's probe on CPU
    return flaky


def test_foreign_card_warmup_retries_view_after_oom(foreign):
    card = torch.device("cuda", 1)
    foreign["arm"](1)
    assert M._probe_torch_grouped_mm_supported(card) is True
    assert _KIND not in M._TRANSPOSED_VIEW_SAFE_BY_KIND
    compiled, copies = _compiled_block(True)
    _check(compiled, 12)
    assert copies == [1], copies   # copy while the verdict is unset
    M._warm_grouped_mm_devices([card])
    assert M._TRANSPOSED_VIEW_SAFE_BY_KIND.get(_KIND) is True, "warm-up skipped the unset view verdict"
    _check(compiled, 20)
    assert copies[-1] == 0, copies


def test_cublas_alloc_failure_is_out_of_memory(flaky):
    alloc = RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`")
    assert M._is_out_of_memory(alloc)
    assert M._is_out_of_memory(RuntimeError("HIPBLAS_STATUS_ALLOC_FAILED when calling `hipblasCreate(handle)`"))
    assert not M._is_out_of_memory(RuntimeError("CUDA error: CUBLAS_STATUS_NOT_SUPPORTED when calling `cublasLtMatmul`"))
    flaky["arm"](1, alloc)
    assert M._transposed_view_probe(_CPU) is None
    flaky["arm"](1, alloc)
    assert M._probe_transposed_view_grouped_mm_is_safe() is False
    assert M._TRANSPOSED_VIEW_GROUPED_MM_SAFE is None, "a cuBLAS allocation failure latched the contiguous copy"
    assert M._probe_transposed_view_grouped_mm_is_safe() is True


def _fp16_sdpa_cards(monkeypatch, capabilities):
    from unsloth_zoo.temporary_patches import gemma4_float32 as patches
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(capabilities))
    monkeypatch.delenv("UNSLOTH_GEMMA4_FP16_SDPA", raising = False)

    def capability(device = None):
        index = torch.cuda.current_device() if device is None else getattr(device, "index", device)
        value = capabilities[index]
        if isinstance(value, Exception): raise value
        return value

    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    captured = []
    monkeypatch.setattr(patches, "patch_forced_float32", lambda cls, name, fn, **kwargs: captured.append(fn))
    fake = types.SimpleNamespace(apply_rotary_pos_emb = None, ALL_ATTENTION_FUNCTIONS = {}, FakeTextAttention = object)
    patches._patch_gemma4_text_attention(fake, "Fake")
    (forward,) = captured
    cells = dict(zip(forward.__code__.co_freevars, (c.cell_contents for c in forward.__closure__)))
    return patches, cells["fp16_sdpa_cards"]


def test_gemma4_failed_capability_query_keeps_float32(monkeypatch):
    patches, cards = _fp16_sdpa_cards(monkeypatch, {0: (8, 0), 1: RuntimeError("CUDA error: unspecified launch failure"),
                                                   2: (7, 5)})
    assert cards == (False, False, True), cards
    assert patches._gemma4_native_bf16(1) is None
