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

"""ROCm auto routing sends base-sized grouped GEMMs to Triton only on a K-major weight; a backward dX whose operand
is not K-major takes the loop inside the Triton op; ROCm auto declines the LoRA fold. ROCm is simulated."""

import types

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_lora_fold as LF
from unsloth_zoo.temporary_patches import moe_utils as MU

DEV = types.SimpleNamespace(type = "cuda", index = 0)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for name in ("UNSLOTH_MOE_GROUPED_TRITON", "UNSLOTH_DISABLE_MOE_TRITON", "UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setattr(MU, "_GROUPED_MM_TRITON_STANDIN", False)


def _rocm(monkeypatch, on = True):
    monkeypatch.setattr(MU, "is_rocm_torch", lambda *a, **k: on)


def _k_major(E, K, N):
    return torch.empty(E, N, K).transpose(-2, -1)        # HF [E, out, in] stack seen as [E, K, N]


def _n_major(E, K, N):
    return torch.empty(E, K, N)


def test_needs_k_major_only_in_rocm_auto(monkeypatch):
    _rocm(monkeypatch, True)
    assert MU._triton_grouped_mm_needs_k_major(0)
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "auto")
    assert MU._triton_grouped_mm_needs_k_major(0)
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    assert not MU._triton_grouped_mm_needs_k_major(0)      # forcing keeps any layout
    monkeypatch.delenv("UNSLOTH_MOE_GROUPED_TRITON")
    monkeypatch.setattr(MU, "_GROUPED_MM_TRITON_STANDIN", True)
    assert not MU._triton_grouped_mm_needs_k_major(0)
    monkeypatch.setattr(MU, "_GROUPED_MM_TRITON_STANDIN", False)
    _rocm(monkeypatch, False)
    assert not MU._triton_grouped_mm_needs_k_major(0)      # NVIDIA unchanged


@pytest.mark.parametrize("E, K, N", [(512, 2560, 1280), (512, 1280, 2560), (128, 2048, 1536), (128, 768, 2048),
                                     (64, 2048, 2048), (64, 1024, 2048), (4, 40, 48)])
def test_rocm_layout_gate(monkeypatch, E, K, N):
    _rocm(monkeypatch, True)
    assert not MU._triton_grouped_mm_layout_declines(DEV, _k_major(E, K, N))
    assert MU._triton_grouped_mm_layout_declines(DEV, _n_major(E, K, N))
    # The backward dX operand of a K-major forward weight is N-major, and the other way round.
    assert MU._triton_grouped_mm_layout_declines(DEV, _k_major(E, K, N).transpose(-2, -1))
    assert not MU._triton_grouped_mm_layout_declines(DEV, _n_major(E, K, N).transpose(-2, -1))


@pytest.mark.parametrize("weight", [_n_major(64, 2048, 16), _n_major(64, 16, 2048), _k_major(8, 32, 2048)])
def test_lora_sized_gemms_not_gated(monkeypatch, weight):
    _rocm(monkeypatch, True)
    assert not MU._triton_grouped_mm_layout_declines(DEV, weight)


def test_no_gate_on_nvidia_or_forced(monkeypatch):
    _rocm(monkeypatch, False)
    assert not MU._triton_grouped_mm_layout_declines(DEV, _n_major(128, 2048, 1536))
    _rocm(monkeypatch, True)
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    assert not MU._triton_grouped_mm_layout_declines(DEV, _n_major(128, 2048, 1536))


@pytest.mark.parametrize("declines", [True, False])
def test_triton_op_body_follows_layout_gate(monkeypatch, declines):
    """The backward dX calls the Triton op with the transposed stack; the op body applies the layout gate."""
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as MG

    E, K, N = 4, 40, 48
    counts = torch.tensor([3, 0, 5, 2])
    offs = torch.cumsum(counts, 0).to(torch.int32)
    wt = _k_major(E, K, N).normal_().transpose(-2, -1)     # dX operand of a K-major forward weight
    grad = torch.randn(int(counts.sum()), N)
    seen, kernel = [], []
    monkeypatch.setattr(MG, "triton_grouped_available", lambda device: True)
    monkeypatch.setattr(MU, "_triton_grouped_mm_layout_declines",
                        lambda device, weight: seen.append(weight.stride()) or declines)
    monkeypatch.setattr(MG, "generic_grouped_mm",
                        lambda i, w, o, *a, **k: kernel.append(w.shape) or MU._grouped_mm_eager(i, w, o))
    monkeypatch.setattr(MU, "_cuda_capturing", lambda device: False)
    gx = MU._grouped_mm_triton_impl(grad, wt, offs)
    ref = torch.cat([grad[s:e] @ wt[i] for i, (s, e) in enumerate(zip([0, 3, 3, 8], [3, 3, 8, 10]))])
    torch.testing.assert_close(gx, ref)
    assert seen == [wt.stride()]
    assert len(kernel) == (0 if declines else 1)


def test_triton_op_body_keeps_kernel_under_capture(monkeypatch):
    """A declined layout still takes the kernel inside a graph capture: the loop would read offsets on the host."""
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as MG

    offs = torch.tensor([3, 3, 8, 10], dtype = torch.int32)
    wt = _k_major(4, 40, 48).normal_().transpose(-2, -1)
    grad = torch.randn(10, 48)
    kernel = []
    monkeypatch.setattr(MG, "triton_grouped_available", lambda device: True)
    monkeypatch.setattr(MU, "_triton_grouped_mm_layout_declines", lambda device, weight: True)
    monkeypatch.setattr(MU, "_cuda_capturing", lambda device: True)
    monkeypatch.setattr(MU, "_grouped_mm_eager", lambda *a, **k: pytest.fail("host loop under capture"))
    monkeypatch.setattr(MG, "generic_grouped_mm", lambda i, w, o, *a, **k: kernel.append(w.shape) or i @ w[0])
    MU._grouped_mm_triton_impl(grad, wt, offs)
    assert kernel == [wt.shape]


@pytest.mark.parametrize("available", [True, False])
def test_loop_fallback_keeps_rows_past_last_offset(monkeypatch, available):
    """Rows past offsets[-1] come back as zeros, so a loop dX matches the forward's row count."""
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as MG

    offs = torch.tensor([3, 3, 8, 10], dtype = torch.int32)
    wt = _k_major(4, 40, 48).normal_().transpose(-2, -1)
    grad = torch.randn(12, 48)
    monkeypatch.setattr(MG, "triton_grouped_available", lambda device: available)
    monkeypatch.setattr(MU, "_triton_grouped_mm_layout_declines", lambda device, weight: True)
    monkeypatch.setattr(MU, "_cuda_capturing", lambda device: False)
    monkeypatch.setattr(MU, "_grouped_mm_supported_on", lambda device: False)
    gx = MU._grouped_mm_triton_impl(grad, wt, offs)
    assert gx.shape == (12, 40)
    ref = torch.cat([grad[s:e] @ wt[i] for i, (s, e) in enumerate(zip([0, 3, 3, 8], [3, 3, 8, 10]))])
    torch.testing.assert_close(gx[:10], ref)
    assert not gx[10:].any()


def _slice_setup(monkeypatch, rocm, capturing = False):
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as MG

    _rocm(monkeypatch, rocm)
    monkeypatch.setattr(MU, "_triton_grouped_mm_max_rows", lambda index, kind = "lora": 64)
    monkeypatch.setattr(MU, "_GROUPED_MM_TRITON_OP", object())
    monkeypatch.setattr(MG, "triton_grouped_available", lambda device: True)
    monkeypatch.setattr(MU, "_cuda_capturing", lambda device: capturing)
    E = 64
    inputs = types.SimpleNamespace(device = DEV, dtype = torch.bfloat16)
    plan = types.SimpleNamespace(num_rows = 8 * E, num_experts = E)
    k_major = torch.empty(E, 512, 256, dtype = torch.bfloat16).transpose(-2, -1)
    return inputs, plan, k_major, k_major.transpose(-2, -1)


@pytest.mark.parametrize("rocm, forced", [(True, False), (True, True), (False, False)])
def test_planned_slice_follows_layout_gate(monkeypatch, rocm, forced):
    """A bnb 4-bit planned slice (selective / capped / chunked dequant) routes like the full-stack Triton op: on ROCm
    auto an N-major base operand (the dX of a K-major forward) takes the loop, so both paths agree bit for bit."""
    inputs, plan, k_major, n_major = _slice_setup(monkeypatch, rocm)
    if forced:
        monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    assert MU._slice_takes_triton(inputs, k_major, plan)
    declined = rocm and not forced
    assert MU._slice_takes_triton(inputs, n_major, plan) is (not declined)
    assert MU._triton_grouped_mm_layout_declines(DEV, n_major) is declined
    assert MU._slice_reads_views(inputs, n_major, plan) is (not declined)


def test_planned_slice_keeps_kernel_under_capture(monkeypatch):
    inputs, plan, _, n_major = _slice_setup(monkeypatch, True, capturing = True)
    assert MU._slice_takes_triton(inputs, n_major, plan)


@pytest.mark.parametrize("ends", [[3, 3, 8, 10], [0, 0, 0, 0]])
def test_loop_fallback_keeps_dtype_under_autocast(monkeypatch, ends):
    """The loop fallback returns inputs' dtype, as the op's fake promises, even inside a cross-dtype autocast."""
    monkeypatch.setattr(MU, "_grouped_mm_supported_on", lambda device: False)
    offs = torch.tensor(ends, dtype = torch.int32)
    x = torch.randn(12, 40, dtype = torch.float16)
    w = torch.randn(4, 40, 48, dtype = torch.float16)
    with torch.no_grad(), torch.autocast("cpu", dtype = torch.bfloat16):
        out = MU._grouped_mm_eager_all_rows(x, w, offs)
    assert out.dtype == torch.float16 and out.shape == (12, 48)
    bounds = [0] + ends
    ref = torch.cat([x[bounds[i]:bounds[i + 1]].float() @ w[i].float() for i in range(4)] + [torch.zeros(12 - ends[-1], 48)])
    torch.testing.assert_close(out.float(), ref, rtol = 2e-3, atol = 2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs a GPU")
@pytest.mark.parametrize("rocm, forced, expected", [(True, False, "layout"), (True, True, None), (False, False, None)])
def test_rocm_auto_declines_lora_fold(monkeypatch, rocm, forced, expected):
    _rocm(monkeypatch, rocm)
    if forced:
        monkeypatch.setenv("UNSLOTH_MOE_GROUPED_TRITON", "1")
    monkeypatch.setattr(MU, "_triton_grouped_mm_max_rows", lambda *a, **k: -1)
    E, K, N, r = 64, 128, 256, 16
    x = torch.randn(64 * 8, K, device = "cuda", dtype = torch.bfloat16)
    first = torch.randn(E, K, r, device = "cuda", dtype = torch.bfloat16)
    second = torch.randn(E, r, N, device = "cuda", dtype = torch.bfloat16)
    base = torch.nn.Parameter(torch.randn(E, N, K, device = "cuda", dtype = torch.bfloat16), requires_grad = False)
    reason = LF.lora_fold_decline_reason(x, first, second, base)
    if expected is None:
        assert reason != "layout"
    else:
        assert reason == expected


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is None, reason = "needs a ROCm GPU")
def test_rocm_declined_layout_captures():
    """Real ROCm: a declined (N-major) operand inside a graph capture runs the kernel, not the host-reading loop."""
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as MG

    E, K, N, rows = 64, 256, 512, 8
    dev = torch.device("cuda", torch.cuda.current_device())
    if not MG.triton_grouped_available(dev):
        pytest.skip("Triton grouped kernels unavailable")
    w = torch.randn(E, K, N, device = dev, dtype = torch.bfloat16)
    assert MU._triton_grouped_mm_layout_declines(dev, w)
    x = torch.randn(E * rows, K, device = dev, dtype = torch.bfloat16)
    offs = torch.arange(1, E + 1, device = dev, dtype = torch.int32) * rows
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        MG.generic_grouped_mm(x, w, offs)       # warm the kernel the capture records (eager takes the loop)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = MU._grouped_mm_triton_impl(x, w, offs)
    x.copy_(torch.randn_like(x))                # replay must read the new inputs, not keep the capture's output
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    eager = MU._grouped_mm_triton_impl(x, w, offs)
    assert out.abs().sum() > 0
    torch.testing.assert_close(out.float(), eager.float(), rtol = 2e-2, atol = 2e-1)


def _kernel_mock(monkeypatch, kernel):
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as MG

    def generic(i, w, o, config_rows = None):
        MG.GENERIC_CALLS["gemm"] += 1        # the real launcher's counter: a side effect dynamo must not trace
        kernel.append(config_rows)
        return MU._grouped_mm_eager(i, w, o)

    monkeypatch.setattr(MG, "generic_grouped_mm", generic)


@pytest.mark.parametrize("declines, capturing", [(False, False), (True, False), (True, True)])
def test_slice_op_body_follows_layout_gate(monkeypatch, declines, capturing):
    """Traced planned slices run the layout gate inside the op, as the full-stack op does (loop unless capturing)."""
    kernel = []
    _kernel_mock(monkeypatch, kernel)
    monkeypatch.setattr(MU, "_triton_grouped_mm_layout_declines", lambda device, weight: declines)
    monkeypatch.setattr(MU, "_cuda_capturing", lambda device: capturing)
    offs = torch.tensor([3, 3, 8, 10], dtype = torch.int32)
    w = torch.randn(4, 40, 48)
    x = torch.randn(10, 40)
    out = MU._grouped_mm_slice_triton_impl(x, w, offs, 640, 64)
    ref = torch.cat([x[s:e] @ w[i] for i, (s, e) in enumerate(zip([0, 3, 3, 8], [3, 3, 8, 10]))])
    torch.testing.assert_close(out, ref)
    assert kernel == ([] if declines and not capturing else [(640, 64)])


@pytest.mark.skipif(not hasattr(torch, "compile"), reason = "needs torch.compile")
def test_planned_slice_compiles_through_the_opaque_op(monkeypatch):
    """A planned slice inside the selective recompute traces fullgraph: the Triton launch (and its counters) stays
    behind an opaque op instead of being traced into the autograd.Function body."""
    kernel = []
    _kernel_mock(monkeypatch, kernel)
    monkeypatch.setattr(MU, "_slice_takes_triton", lambda inputs, weight, plan: True)
    monkeypatch.setattr(MU, "_slice_reads_views", lambda inputs, weight, plan: True)
    monkeypatch.setattr(MU, "_triton_grouped_mm_layout_declines", lambda device, weight: False)
    monkeypatch.setattr(MU, "_cuda_capturing", lambda device: False)
    E = 4
    w = torch.randn(E, 40, 48)
    counts = torch.tensor([3, 0, 5, 2])
    offs = torch.cumsum(counts, 0).to(torch.int32)
    plan = MU._SelectiveDequantPlan(E, 10, [(slice(0, E), 0, 10, offs)])
    x = torch.randn(10, 40, requires_grad = True)

    def f(x):
        return MU._GroupedMMSelectiveRecompute.apply(x, lambda experts: w[experts], plan)

    torch._dynamo.reset()
    out = torch.compile(f, backend = "eager", fullgraph = True)(x)
    out.sum().backward()
    ref = torch.cat([x[s:e] @ w[i] for i, (s, e) in enumerate(zip([0, 3, 3, 8], [3, 3, 8, 10]))])
    torch.testing.assert_close(out, ref.detach())
    assert kernel and all(rows == (10, E) for rows in kernel)
    torch._dynamo.reset()
