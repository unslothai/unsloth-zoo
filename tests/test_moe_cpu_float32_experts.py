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

"""Quantized MoE experts on a CPU without native bf16 compute in float32: torch emulates bf16 GEMMs there, so the
bf16 expert path made a 4-expert Qwen3-MoE GGUF LoRA step 100 s against 4 s for the same model dequantized."""

import sys

import pytest
import torch

import unsloth_zoo.packed_experts as pe
from unsloth_zoo.temporary_patches import moe_utils as mu

import test_packed_experts_moe as tp


@pytest.fixture(autouse = True)
def _restore_cached_answer():
    # moe_utils (and its compile-cache copy) hold this list itself: restore it in place.
    cached = list(getattr(pe, "CPU_BF16_NATIVE", []))
    yield
    if cached:
        pe.CPU_BF16_NATIVE[:] = cached


def _forget():
    if hasattr(pe, "CPU_BF16_NATIVE"):
        pe.CPU_BF16_NATIVE[0] = None


@pytest.fixture
def cpu_bf16(monkeypatch):
    """Pins whether the CPU computes bf16 in hardware, as the CPU route reads it (unsloth_zoo.cpu.runtime)."""
    runtime = pytest.importorskip("unsloth_zoo.cpu.runtime")

    def pin(native):
        monkeypatch.setattr(runtime, "cpu_bf16_supported", lambda: native)
        monkeypatch.setitem(sys.modules, "unsloth_zoo.cpu.runtime", runtime)
        _forget()
    return pin


def test_float32_compute_on_a_cpu_without_native_bf16(cpu_bf16):
    x32 = torch.randn(4, 8)
    cpu_bf16(False)
    assert mu.moe_compute_dtype(x32) is torch.float32
    # A half activation, autocast and other devices keep their 16-bit dtype.
    assert mu.moe_compute_dtype(x32.bfloat16()) is torch.bfloat16
    assert mu.moe_compute_dtype(x32.half()) is torch.float16
    assert mu.moe_compute_dtype(torch.empty(4, 8, device = "meta")) is torch.bfloat16
    with torch.autocast("cpu", dtype = torch.bfloat16):
        assert mu.moe_compute_dtype(x32) is torch.bfloat16


def test_bf16_compute_on_a_cpu_with_native_bf16(cpu_bf16):
    cpu_bf16(True)
    assert mu.moe_compute_dtype(torch.randn(4, 8)) is torch.bfloat16


def test_unknown_cpu_keeps_bf16(monkeypatch):
    # No CPU route loaded (a GPU host running a CPU reference): the previous 16-bit choice, nothing imported.
    monkeypatch.delitem(sys.modules, "unsloth_zoo.cpu.runtime", raising = False)
    _forget()
    assert mu.moe_compute_dtype(torch.randn(4, 8)) is torch.bfloat16
    assert "unsloth_zoo.cpu.runtime" not in sys.modules


def test_trace_reads_the_cached_answer_without_a_graph_break(cpu_bf16):
    cpu_bf16(False)
    mu.moe_compute_dtype(torch.ones(2, 8))   # the eager read the CPU loader does at load
    torch._dynamo.reset()
    explained = torch._dynamo.explain(lambda x: x.to(mu.moe_compute_dtype(x)) * 2)(torch.ones(2, 8))
    assert explained.graph_break_count == 0, [str(b.reason)[:200] for b in explained.break_reasons]
    torch._dynamo.reset()


def _oracle(dense_model, x, idx, w):
    """The dense twin in float64: forward + backward of the same loss, every product exact enough to judge float32."""
    model = dense_model.double()
    xi = x.double().clone().requires_grad_(True)
    out = model(xi, idx, w.double())
    out.pow(2).mean().backward()
    grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    grads["x"] = xi.grad.clone()
    return out.detach(), grads


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_packed_lora_step_runs_float32_on_a_cpu_without_native_bf16(monkeypatch, cpu_bf16, fmt):
    """End to end on CPU: the packed stack's GEMMs (forward and dX) get float32 rows, and the float32 step matches a
    float64 oracle far closer than the bf16 one did."""
    monkeypatch.setenv("UNSLOTH_PACKED_EXPERTS_FUSED", "0")
    monkeypatch.setenv("UNSLOTH_MOE_LORA_FOLD", "0")
    import unsloth_zoo.mxfp4_stacked_experts as mse
    seen = []
    impl = mse._chunked_grouped_mm

    def spy(inputs, param, counts, ends, dtype, transpose, *args, **kwargs):
        # Every packed format's dequantize + grouped GEMM (GGUF's own op included) comes through here.
        seen.append((inputs.dtype, bool(transpose)))
        return impl(inputs, param, counts, ends, dtype, transpose, *args, **kwargs)
    monkeypatch.setattr(mse, "_chunked_grouped_mm", spy)

    errors = {}
    for native in (False, True):
        cpu_bf16(native)
        packed_model, dense_model = tp._pair(fmt, "cpu", dtype = torch.float32)
        x, idx, w = tp._route("cpu", dtype = torch.float32)
        seen.clear()
        out, grads = tp._train_step(packed_model, x, idx, w)
        compute = torch.float32 if not native else torch.bfloat16
        # Forward (x @ W^T) and dX (grad @ W) of both projections, all in the compute dtype.
        assert {t for _, t in seen} == {True, False}, seen
        assert {d for d, _ in seen} == {compute}, seen
        ref_out, ref_grads = _oracle(dense_model, x, idx, w)
        assert out.dtype == compute
        scale = ref_out.abs().max()
        errors[native] = float((out.double() - ref_out).abs().max() / scale)
        if not native:
            assert errors[native] < 1e-5, errors
            for name, ref in ref_grads.items():
                got = grads[name].double()
                assert float((got - ref).abs().max() / ref.abs().max()) < 1e-4, name
    assert errors[False] * 100 < errors[True], errors
