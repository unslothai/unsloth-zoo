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

"""A transposed-view probe that ran out of memory leaves no verdict. A trace must then take the contiguous copy without
calling the compiler-disabled probe (a graph break, fatal under fullgraph=True), and an eager warm-up must probe again
so compiled code returns to the view. cuBLAS allocation failures count as out of memory. A Gemma 4 card whose
capability query fails keeps float32 SDPA operands."""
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


@pytest.fixture
def flaky(monkeypatch):
    """torch._grouped_mm stand-in: eager calls raise `exc` while `state['fail']` > 0; traced calls always compute."""
    state = {"fail": 0, "exc": None, "eager_calls": 0}

    def grouped_mm(x, w, offs = None):
        if not torch.compiler.is_compiling():
            state["eager_calls"] += 1
            if state["fail"] > 0:
                state["fail"] -= 1
                raise state["exc"]
        return _traceable_grouped_mm(x, w, offs)

    monkeypatch.setattr(torch, "_grouped_mm", grouped_mm, raising = False)   # absent on torch 2.4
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
    return state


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
    w = torch.randn(4, 16, 8, generator = gen).transpose(-2, -1).requires_grad_(True)   # stored [E, N, K]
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
    flaky["arm"](1)   # the support probe passes (stubbed); its view probe runs out of memory
    assert M._probe_torch_grouped_mm_supported() is True
    assert M._TRANSPOSED_VIEW_GROUPED_MM_SAFE is None
    compiled, copies = _compiled_block(fullgraph)
    counters.clear()
    calls = flaky["eager_calls"]
    for rows in (12, 20, 28):
        _check(compiled, rows)   # main: fullgraph=True raised Unsupported on the compiler-disabled probe
    assert not counters["graph_break"], dict(counters["graph_break"])
    assert flaky["eager_calls"] == calls, "a trace ran the view probe"
    assert M._TRANSPOSED_VIEW_GROUPED_MM_SAFE is None and copies and all(copies), copies
    # Eager warm-up probes again; the compiled block recompiles onto the view.
    assert M._transposed_view_grouped_mm_is_safe() is True
    seen = len(copies)
    _check(compiled, 12)
    assert len(copies) > seen and copies[-1] == 0, copies


def test_cold_trace_still_probes_eagerly(flaky, monkeypatch):
    """No support verdict yet: the trace keeps the eager probe (unchanged), it does not assume an OOM."""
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
    # Device warm-up (installer / backend warm) reuses the cached support verdict and must still ask the view probe.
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
    assert cards == (False, False, True), cards   # sm80 fp32, failed query fp32 (main: fp16), T4 fp16
    assert patches._gemma4_native_bf16(1) is None
