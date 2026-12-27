# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import types

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_lora_fold as LF
from unsloth_zoo.temporary_patches import moe_utils as MU

DEV = types.SimpleNamespace(type = "cuda", index = 0)


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    for name in ("UNSLOTH_MOE_GROUPED_TRITON", "UNSLOTH_DISABLE_MOE_TRITON", "UNSLOTH_MOE_GROUPED_TRITON_MAX_ROWS",
                 "UNSLOTH_ROCM_WIDE_LORA"):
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
    assert not MU._triton_grouped_mm_needs_k_major(0)


@pytest.mark.parametrize("E, K, N", [(512, 2560, 1280), (512, 1280, 2560), (128, 2048, 1536), (128, 768, 2048),
                                     (64, 2048, 2048), (64, 1024, 2048), (4, 40, 48)])
def test_rocm_layout_gate(monkeypatch, E, K, N):
    _rocm(monkeypatch, True)
    monkeypatch.setenv("UNSLOTH_ROCM_WIDE_LORA", "0")     # on an R9700 the smallest size counts as a LoRA product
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
    """Under graph capture a declined layout takes the kernel: the loop reads offsets on the host."""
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
    """Rows past offsets[-1] are zeros, so a loop dX matches the forward's row count."""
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
    """The loop must return inputs' dtype, as the op's fake promises, even under autocast."""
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
        MG.GENERIC_CALLS["gemm"] += 1
        kernel.append(config_rows)
        return MU._grouped_mm_eager(i, w, o)

    monkeypatch.setattr(MG, "generic_grouped_mm", generic)
    # CPU tensors have no device policy, so stub the row cutoff.
    monkeypatch.setattr(MU, "_triton_grouped_mm_rows_ok_at_run", lambda *args, **kwargs: True)


@pytest.mark.parametrize("declines, capturing", [(False, False), (True, False), (True, True)])
def test_slice_op_body_follows_layout_gate(monkeypatch, declines, capturing):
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


@pytest.mark.parametrize("rocm, arch, switch, limit", [
    (True, "gfx1201", None, 128), (True, "gfx1201:sramecc-:xnack-", None, 128), (True, "gfx1201", "0", 32), (True, "gfx1200", None, 128),
    (True, "gfx1151", None, 32), (True, "gfx1100", None, 32), (True, "", None, 32), (False, "gfx1201", None, 32),
])
def test_wide_lora_counts_as_lora_only_on_measured_radeon_cards(monkeypatch, rocm, arch, switch, limit):
    _rocm(monkeypatch, rocm)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index = None: types.SimpleNamespace(gcnArchName = arch))
    monkeypatch.setattr(MU, "_triton_grouped_mm_max_rows", lambda index, kind = "lora": -1 if kind == "lora" else 0)
    if switch is not None:
        monkeypatch.setenv("UNSLOTH_ROCM_WIDE_LORA", switch)
    assert MU._triton_grouped_mm_lora_max_rank(0) == limit
    for E in (8, 128):
        for rank in (8, 32, 33, 48, 64, 128, 129, 704):
            on = rank <= limit
            for K, N in ((2048, rank), (rank, 2048)):
                assert (MU._triton_grouped_mm_kind(K, N, E, 0) == "lora") is on
                assert MU._triton_grouped_mm_rows_ok(DEV, 4096, E, K, N) is on
                assert MU._triton_grouped_mm_class_on(0, K, N, E) is on
                assert MU._triton_grouped_mm_layout_declines(DEV, _n_major(E, K, N)) is (rocm and not on)


def _radeon_cards(monkeypatch, *archs):
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    _rocm(monkeypatch, True)
    monkeypatch.setattr(mg, "triton", object())
    monkeypatch.setattr(MU, "_GROUPED_MM_TRITON_OP", object())
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_POLICY", {})
    monkeypatch.setattr(MU, "_TRITON_GROUPED_MM_CAPABILITY",
                        {i: (int(arch[3:5]), int(arch[5])) for i, arch in enumerate(archs)})
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: types.SimpleNamespace(gcnArchName = archs[index]))


@pytest.mark.parametrize("platform, lora", [("win32", 0), ("linux", -1)])
def test_wide_lora_leaves_windows_on_its_paths(monkeypatch, platform, lora):
    _radeon_cards(monkeypatch, "gfx1201")
    monkeypatch.setattr(MU.sys, "platform", platform)
    limits = {kind: MU._triton_grouped_mm_max_rows(0, kind) for kind in ("lora", "many", "mid", "few", "dw", "dw_few")}
    assert limits == {"lora": lora, "many": 0, "mid": 0, "few": 0, "dw": 0, "dw_few": 0}
    for rank in (16, 64, 128):
        assert MU._triton_grouped_mm_rows_ok(DEV, 512, 32, 2048, rank) is (lora != 0)


def test_wide_lora_limit_belongs_to_the_card_of_the_tensor(monkeypatch):
    _radeon_cards(monkeypatch, "gfx1151", "gfx1201")
    assert [MU._triton_grouped_mm_lora_max_rank(index) for index in (0, 1, None)] == [32, 128, 32]
    for index, wide in ((0, False), (1, True)):
        device = types.SimpleNamespace(type = "cuda", index = index)
        assert MU._triton_grouped_mm_rows_ok(device, 512, 32, 2048, 32)
        assert MU._triton_grouped_mm_rows_ok(device, 512, 32, 2048, 64) is wide


@pytest.mark.parametrize("wide", [True, False])
def test_wide_lora_gradient_takes_the_same_kernel(monkeypatch, wide):
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    monkeypatch.setattr(MU, "_triton_grouped_mm_lora_max_rank", lambda index: 128 if wide else 32)
    monkeypatch.setattr(MU, "_triton_grouped_mm_max_rows", lambda index, kind = "lora": -1 if kind == "lora" else 0)
    monkeypatch.setattr(MU, "_sm75_wgrad", lambda *args: None)
    monkeypatch.setattr(MU, "_cuda_capturing", lambda device: False)
    monkeypatch.setattr(mg, "triton_grouped_available", lambda device: True)
    monkeypatch.setattr(mg, "generic_grouped_wgrad", lambda *args: "kernel")
    monkeypatch.setattr(MU, "_grouped_mm_fp16_wgrad_eager", lambda *args: torch.zeros(1))
    offsets = torch.tensor([3, 8], dtype = torch.int32)
    for K, N in ((256, 64), (64, 256)):
        out = MU._grouped_mm_triton_wgrad_impl(torch.zeros(8, K), torch.zeros(8, N), offsets)
        assert (out == "kernel") if wide else torch.is_tensor(out)
    assert MU._grouped_mm_triton_wgrad_impl(torch.zeros(8, 256), torch.zeros(8, 32), offsets) == "kernel"
    assert torch.is_tensor(MU._grouped_mm_triton_wgrad_impl(torch.zeros(8, 256), torch.zeros(8, 192), offsets))


@pytest.mark.parametrize("on_card", [False, True])
def test_wide_lora_forward_and_backward_take_the_same_path(monkeypatch, on_card):
    from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
    if on_card and not (torch.cuda.is_available() and mg.triton_grouped_available(torch.device("cuda", 0))):
        pytest.skip("needs a card with Triton")
    calls, device, dtype = [], torch.device("cuda" if on_card else "cpu"), torch.bfloat16 if on_card else torch.float32

    def mm(inputs, weight, offsets):
        calls.append("mm")
        return kernel(inputs, weight, offsets) if on_card else MU._grouped_matmul_loop(inputs, weight, offsets)

    def wgrad(inputs, grad, offsets, E):
        calls.append("wgrad")
        return kernel_wgrad(inputs, grad, offsets, E) if on_card else MU._grouped_mm_fp16_wgrad_eager(inputs, grad, offsets)

    kernel, kernel_wgrad = mg.generic_grouped_mm, mg.generic_grouped_wgrad
    monkeypatch.setattr(mg, "generic_grouped_mm", mm)
    monkeypatch.setattr(mg, "generic_grouped_wgrad", wgrad)
    monkeypatch.setattr(mg, "triton_grouped_available", lambda device: True)
    monkeypatch.setattr(MU, "_triton_grouped_mm_needs_k_major", lambda index: True)
    monkeypatch.setattr(MU, "_triton_grouped_mm_lora_max_rank", lambda index: 128)
    monkeypatch.setattr(MU, "_triton_grouped_mm_max_rows", lambda index, kind = "lora": -1 if kind == "lora" else 0)
    monkeypatch.setattr(MU, "_sm75_mm", lambda *args: None)
    monkeypatch.setattr(MU, "_sm75_wgrad", lambda *args: None)
    if not on_card:
        monkeypatch.setattr(MU, "_triton_grouped_mm_wanted", lambda x, w: MU._triton_grouped_mm_rows_ok(x.device, x.shape[0], *w.shape))
    for E in (8, 96):
        offsets = (torch.arange(E, device = device, dtype = torch.int32) + 1) * 2
        for rank in (32, 48, 128, 136):
            for K, N in ((256, rank), (rank, 256)):
                x = torch.randn(2 * E, K, device = device, dtype = dtype, requires_grad = True)
                w = torch.randn(E, K, N, device = device, dtype = dtype, requires_grad = True)
                calls.clear()
                out = MU._grouped_mm_with_backward_fix(x, w, offsets)
                assert calls == (["mm"] if rank <= 128 else []), (E, K, N)
                out.backward(torch.ones_like(out))
                assert sorted(calls) == (["mm", "mm", "wgrad"] if rank <= 128 else []), (E, K, N)
                groups = torch.arange(2 * E, device = device) // 2
                g = torch.ones(2 * E, 1, N, device = device)
                want = torch.bmm(x[:, None].float(), w[groups].float())[:, 0]
                want_x = torch.bmm(g, w[groups].float().transpose(1, 2))[:, 0]
                want_w = torch.zeros(E, K, N, device = device).index_add_(0, groups, torch.bmm(x[:, :, None].float(), g))
                for got, true in ((out, want), (x.grad, want_x), (w.grad, want_w)):
                    assert (got.float() - true).norm() <= 0.01 * true.norm(), (E, K, N)
