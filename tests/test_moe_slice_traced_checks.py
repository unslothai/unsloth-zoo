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

"""Planned MoE slices under torch.compile and MXFP4 availability with an int device index (CPU only)."""
from types import SimpleNamespace

import pytest
import torch

import unsloth_zoo.mxfp4_gemm as MX
import unsloth_zoo.temporary_patches.moe_utils as MU
from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg


def _cuda_slice_operands():
    inputs = SimpleNamespace(device = torch.device("cuda", 0), dtype = torch.bfloat16)
    weight = SimpleNamespace(shape = (4, 40, 48), dtype = torch.bfloat16)
    plan = SimpleNamespace(num_rows = 10, num_experts = 4)
    return inputs, weight, plan


def test_traced_slice_gate_never_runs_the_self_check_in_the_trace(monkeypatch):
    # Cold traced call: triton_grouped_available would trace the self-check's Generator / .item() / kernel launches.
    def traced_self_check(device):
        raise AssertionError("triton_grouped_available traced inside the compiled graph")

    seen = []
    monkeypatch.setattr(mg, "triton_grouped_available", traced_self_check)
    monkeypatch.setattr(MU, "_triton_grouped_self_check_passed", lambda t, i: seen.append((t, i)) or True)
    monkeypatch.setattr(MU, "_GROUPED_MM_TRITON_OP", object())
    monkeypatch.setattr(MU, "_triton_grouped_mm_rows_ok", lambda *a: True)
    monkeypatch.setattr(MU, "_triton_grouped_mm_layout_declines", lambda device, weight: False)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert MU._slice_takes_triton(*_cuda_slice_operands()) is True
    assert seen == [("cuda", 0)]


@pytest.mark.skipif(not hasattr(torch, "compile"), reason = "needs torch.compile")
def test_constant_self_check_holds_fullgraph(monkeypatch):
    # The wrapper the traced gate uses keeps a cold, graph-breaking self-check out of a fullgraph trace.
    def cold_self_check(device):
        g = torch.Generator(device = "cpu").manual_seed(0)
        return bool(torch.rand(2, generator = g).sum().item() >= 0)

    monkeypatch.setattr(mg, "triton_grouped_available", cold_self_check)
    torch._dynamo.reset()
    try:
        f = torch.compile(lambda x: x + 1 if MU._triton_grouped_self_check_passed("cuda", 0) else x - 1,
                          backend = "eager", fullgraph = True)
        torch.testing.assert_close(f(torch.zeros(3)), torch.ones(3))
    finally:
        torch._dynamo.reset()


@pytest.mark.parametrize("declines", [False, True])
def test_traced_slice_copies_the_weight_when_the_op_body_declines(monkeypatch, declines):
    # Eager: a declined slice copies before the loop; traced, the gate passes and the op body takes the loop.
    monkeypatch.setattr(MU, "_slice_takes_triton", lambda inputs, weight, plan: True)
    monkeypatch.setattr(MU, "_triton_grouped_mm_layout_declines", lambda device, weight: declines)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    w = torch.randn(4, 40, 48)
    out = MU._transposed_for_slice(w, torch.randn(10, 48), None)
    assert out.is_contiguous() is declines
    torch.testing.assert_close(out, w.transpose(-2, -1))


@pytest.mark.parametrize("fn", ["mxfp4_gemm_available", "mxfp4_grouped_gemv_available"])
def test_mxfp4_available_takes_an_int_device_index(monkeypatch, fn):
    monkeypatch.setattr(MX, "_AVAILABLE_DTYPE", {})
    monkeypatch.setattr(MX, "_TRACE_AVAILABLE", {})
    monkeypatch.setattr(MX, "mxfp4_grouped_mm_available", lambda device = None: True)
    monkeypatch.setattr(MX, "_probe_dense", lambda device, dtype: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (9, 0))
    monkeypatch.setattr(MX, "is_rocm_torch", lambda t: False, raising = False)
    assert getattr(MX, fn)(0) is True
    # Same cache entry as torch.device("cuda", 0).
    assert ("cuda:0", torch.bfloat16) in MX._AVAILABLE_DTYPE
