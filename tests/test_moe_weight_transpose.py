# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""transpose_expert_bank must equal transpose(-2, -1).contiguous() bit for bit, values, strides and gradients."""

import contextlib
from types import SimpleNamespace

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_weight_transpose as mwt

_GPU = torch.cuda.is_available() and mwt.triton is not None


def _reset():
    for key in mwt.MOE_WEIGHT_TRANSPOSE_STATS:
        mwt.MOE_WEIGHT_TRANSPOSE_STATS[key] = 0
    mwt._TRITON_TRANSPOSE_FAILED.clear()


def test_cpu_bank_keeps_the_torch_copy(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_TRITON_TRANSPOSE", "1")
    _reset()
    w = torch.randn(3, 5, 7)
    out = mwt.transpose_expert_bank(w)
    assert torch.equal(out, w.transpose(-2, -1).contiguous()) and out.is_contiguous()
    assert mwt.MOE_WEIGHT_TRANSPOSE_STATS == {"triton": 0, "torch": 1}


def test_already_output_major_storage_is_not_copied():
    _reset()
    w = torch.randn(2, 6, 4).transpose(-2, -1)
    out = mwt.transpose_expert_bank(w)
    assert out.data_ptr() == w.data_ptr()


def test_env_choice(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_TRITON_TRANSPOSE", raising = False)
    assert mwt._env_choice() is None
    monkeypatch.setenv("UNSLOTH_MOE_TRITON_TRANSPOSE", "0")
    assert mwt._env_choice() is False
    monkeypatch.setenv("UNSLOTH_MOE_TRITON_TRANSPOSE", "1")
    assert mwt._env_choice() is True


@pytest.mark.skipif(not _GPU, reason = "needs a CUDA / HIP GPU and Triton")
@pytest.mark.parametrize("rocm", [False, True])
def test_default_is_rocm_only(monkeypatch, rocm):
    monkeypatch.delenv("UNSLOTH_MOE_TRITON_TRANSPOSE", raising = False)
    monkeypatch.setattr(mwt, "is_rocm_torch", lambda torch_mod = None: rocm)
    assert mwt._triton_transpose_applies(torch.empty(2, 32, 48, device = "cuda")) is rocm


def test_failed_launch_falls_back(monkeypatch):
    monkeypatch.setattr(mwt, "_triton_transpose_applies", lambda w: True)

    def boom(w):
        raise RuntimeError("no backend")

    monkeypatch.setattr(mwt, "_launch", boom)
    _reset()
    w = torch.randn(2, 3, 4)
    out = mwt.transpose_expert_bank(w)
    assert torch.equal(out, w.transpose(-2, -1).contiguous())
    assert mwt.MOE_WEIGHT_TRANSPOSE_STATS["torch"] == 1 and w.device in mwt._TRITON_TRANSPOSE_FAILED
    _reset()


def test_oom_is_not_swallowed(monkeypatch):
    monkeypatch.setattr(mwt, "_triton_transpose_applies", lambda w: True)

    def oom(w):
        raise torch.cuda.OutOfMemoryError("oom")

    monkeypatch.setattr(mwt, "_launch", oom)
    _reset()
    with pytest.raises(torch.cuda.OutOfMemoryError):
        mwt.transpose_expert_bank(torch.randn(2, 3, 4))
    assert not mwt._TRITON_TRANSPOSE_FAILED


@pytest.mark.skipif(not _GPU, reason = "needs a CUDA / HIP GPU and Triton")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("shape", [(8, 256, 384), (3, 48, 80), (2, 17, 33), (1, 3, 64)])
def test_gpu_bitwise_equal(monkeypatch, dtype, shape):
    monkeypatch.setenv("UNSLOTH_MOE_TRITON_TRANSPOSE", "1")
    _reset()
    w = torch.randn(*shape, device = "cuda").to(dtype)
    out = mwt.transpose_expert_bank(w)
    ref = w.transpose(-2, -1).contiguous()
    assert out.shape == ref.shape and out.stride() == ref.stride() and out.dtype == ref.dtype
    assert torch.equal(out.view(torch.int8 if dtype != torch.float32 else torch.int32).view(-1),
                       ref.view(torch.int8 if dtype != torch.float32 else torch.int32).view(-1))
    assert mwt.MOE_WEIGHT_TRANSPOSE_STATS["triton"] == 1


@pytest.mark.skipif(not _GPU, reason = "needs a CUDA / HIP GPU and Triton")
def test_gpu_strided_source_keeps_aten_and_kill_switch(monkeypatch):
    big = torch.randn(4, 96, 160, device = "cuda", dtype = torch.bfloat16)
    monkeypatch.setenv("UNSLOTH_MOE_TRITON_TRANSPOSE", "1")
    _reset()
    w = big[:, 16:80, :128]
    assert torch.equal(mwt.transpose_expert_bank(w), w.transpose(-2, -1).contiguous())
    assert mwt.MOE_WEIGHT_TRANSPOSE_STATS == {"triton": 0, "torch": 1}
    _reset()
    assert torch.equal(mwt.transpose_expert_bank(big), big.transpose(-2, -1).contiguous())
    assert mwt.MOE_WEIGHT_TRANSPOSE_STATS == {"triton": 1, "torch": 0}
    monkeypatch.setenv("UNSLOTH_MOE_TRITON_TRANSPOSE", "0")
    _reset()
    assert torch.equal(mwt.transpose_expert_bank(big), big.transpose(-2, -1).contiguous())
    assert mwt.MOE_WEIGHT_TRANSPOSE_STATS == {"triton": 0, "torch": 1}


@pytest.mark.skipif(not _GPU, reason = "needs a CUDA / HIP GPU and Triton")
def test_gpu_gradient_matches_torch(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_TRITON_TRANSPOSE", "1")
    base = torch.randn(4, 64, 96, device = "cuda", dtype = torch.bfloat16)
    g = torch.randn(4, 96, 64, device = "cuda", dtype = torch.bfloat16)
    grads = []
    for fn in (mwt.transpose_expert_bank, lambda t: t.transpose(-2, -1).contiguous()):
        w = base.clone().requires_grad_(True)
        (fn(w).float() * g.float()).sum().backward()
        grads.append(w.grad)
    assert torch.equal(grads[0], grads[1]) and grads[0].stride() == grads[1].stride()


def _spy_launch(monkeypatch):
    calls = []

    def launch(w):
        calls.append(w.shape)
        return torch.empty(w.shape[0], w.shape[2], w.shape[1], dtype = w.dtype, device = w.device)

    monkeypatch.setattr(mwt, "_triton_transpose_applies", lambda w: True)
    monkeypatch.setattr(mwt, "_launch", launch)
    _reset()
    return calls


def test_make_fx_records_the_torch_copy(monkeypatch):
    from torch.fx.experimental.proxy_tensor import make_fx
    calls = _spy_launch(monkeypatch)
    gm = make_fx(mwt.transpose_expert_bank)(torch.randn(2, 3, 5))
    assert calls == []
    w = torch.randn(2, 3, 5)
    assert torch.equal(gm(w), w.transpose(-2, -1).contiguous())
    _reset()


@pytest.mark.skipif(not hasattr(torch.jit, "trace"), reason = "torch 2.16 removed torch.jit.trace")
def test_jit_trace_records_the_torch_copy(monkeypatch):
    calls = _spy_launch(monkeypatch)
    traced = torch.jit.trace(mwt.transpose_expert_bank, (torch.randn(2, 3, 5),), check_trace = False)
    assert calls == [] and not mwt._TRITON_TRANSPOSE_FAILED
    w = torch.randn(2, 3, 5)
    assert torch.equal(traced(w), w.transpose(-2, -1).contiguous())
    _reset()


def test_functorch_transform_takes_the_torch_copy(monkeypatch):
    calls = _spy_launch(monkeypatch)
    w = torch.randn(4, 2, 3, 5)
    out = torch.vmap(mwt.transpose_expert_bank)(w)
    assert calls == [] and torch.equal(out, w.transpose(-2, -1).contiguous())
    _reset()


def test_device_context_still_launches(monkeypatch):
    calls = _spy_launch(monkeypatch)
    with torch.device("cpu"):
        mwt.transpose_expert_bank(torch.randn(2, 3, 5))
    assert calls == [(2, 3, 5)]
    _reset()


@pytest.mark.skipif(not _GPU, reason = "needs a CUDA / HIP GPU and Triton")
def test_negative_view_takes_the_torch_copy(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_TRITON_TRANSPOSE", "1")
    _reset()
    src = torch.randn(2, 32, 48, device = "cuda")
    w = torch._neg_view(src)
    assert w.is_neg() and not mwt._triton_transpose_applies(w)
    out = mwt.transpose_expert_bank(w)
    assert torch.equal(out, (-src).transpose(-2, -1).contiguous())
    assert mwt.MOE_WEIGHT_TRANSPOSE_STATS == {"triton": 0, "torch": 1}
    _reset()


@pytest.mark.skipif(not _GPU, reason = "needs a CUDA / HIP GPU and Triton")
@pytest.mark.parametrize("enabled", [False, True])
def test_rank_major_expert_lora_operand(monkeypatch, enabled):
    from unsloth_zoo.temporary_patches import moe_utils as mu

    on = "1" if torch.version.hip is not None else "auto"  # a Radeon that is not measured is off by default
    monkeypatch.setenv("UNSLOTH_MOE_TRITON_TRANSPOSE", on if enabled else "0")
    calls = []
    original = mu._moe_lora_b_column_permutation

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(mu, "_moe_lora_b_column_permutation", counted)
    dim, rank, experts = 129, 16, 96
    w = torch.nn.Parameter(torch.randn(dim, rank * experts, device = "cuda"))
    out = mu._ExpertMajorGroupedOperand.apply(w, experts, rank, mu.LORA_B_LAYOUT_RANK_MAJOR)
    assert out.is_contiguous() and torch.equal(out, w.view(dim, rank, experts).permute(2, 1, 0))
    g = torch.randn_like(out)
    out.backward(g)
    assert torch.equal(w.grad, g.permute(2, 1, 0).reshape_as(w))
    assert len(calls) == (0 if enabled else 2)


@pytest.mark.skipif(mwt.triton is None, reason = "needs Triton")
def test_every_layer_of_a_chain_launches_the_expert_lora_kernel(monkeypatch):
    from unsloth_zoo.temporary_patches import moe_utils as mu

    dim, rank, experts, layers = 96, 4, 40, 4
    launches = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(src, dst, rows, cols, stride_batch, stride_row, **options):
                launches.append(options)
                view = src.as_strided((rows, rank, cols), (stride_row, stride_batch, 1))
                dst.copy_(view.permute(2, 1, 0))
            return launch

    def run(declined):
        monkeypatch.setattr(mwt, "_lora_b_decline", lambda *args: declined)
        torch.manual_seed(0)
        weights = [torch.nn.Parameter(torch.randn(dim, rank * experts)) for _ in range(layers)]
        x = torch.randn(experts, 3, dim)
        for w in weights:
            b = mu._ExpertMajorGroupedOperand.apply(w, experts, rank, mu.LORA_B_LAYOUT_RANK_MAJOR)
            x = x + torch.bmm(torch.bmm(x, b.transpose(1, 2)).tanh(), b)
        x.sum().backward()
        return [x.detach()] + [w.grad for w in weights]

    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(mwt, "_transpose_last2_kernel", Kernel())
    want = run(declined = True)
    assert not launches
    got = run(declined = False)
    assert len(launches) == 2 * layers and not mwt._LORA_B_FAILED
    assert all(o["INTERLEAVED"] and o["enable_fp_fusion"] for o in launches)
    assert all(torch.equal(a, b) for a, b in zip(got, want))


@pytest.mark.parametrize("arch,env,declined", [
    ("gfx1201", None, False), ("gfx1201:sramecc-:xnack-", None, False), ("gfx1201", "0", True), ("gfx1200", None, False),
    ("gfx1151", None, False), ("gfx1100", None, True), ("gfx1100", "1", False), ("", None, True), (None, None, False),
])
def test_expert_lora_kernel_runs_on_measured_radeon_cards(monkeypatch, arch, env, declined):
    monkeypatch.delenv("UNSLOTH_MOE_TRITON_TRANSPOSE", raising = False)
    if env is not None:
        monkeypatch.setenv("UNSLOTH_MOE_TRITON_TRANSPOSE", env)
    monkeypatch.setattr(mwt, "is_rocm_torch", lambda *a: arch is not None)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: SimpleNamespace(gcnArchName = arch))
    monkeypatch.setattr(mwt, "triton", object())
    device = torch.device("cuda", 0)

    class Weight:
        dtype = torch.float32

        def __init__(self):
            self.device = device

        def is_contiguous(self):
            return True

        def is_neg(self):
            return False

        is_conj = is_neg

        def numel(self):
            return 64 * 4 * 64

    monkeypatch.setattr(mwt.torch, "Tensor", Weight)
    monkeypatch.setattr(mwt, "is_cpp_fake_tensor", lambda w: False)
    monkeypatch.setattr(mwt, "_traced", lambda: False)
    assert mwt._lora_b_decline(Weight(), 64, 4, 64) is declined
    if arch and env is None:
        assert mwt._lora_b_decline(Weight(), 128, 4, 32) is True  # too few experts


@pytest.mark.parametrize("rocm,arch,experts,launched", [
    (True, "gfx1201", 64, True), (True, "gfx1200", 128, True), (True, "gfx1151", 256, True),
    (True, "gfx1201", 32, False), (True, "gfx1151", 63, False), (True, "gfx1100", 128, False), (False, None, 32, True),
])
def test_value_and_gradient_take_the_same_path_in_a_chain(monkeypatch, rocm, arch, experts, launched):
    from unsloth_zoo.temporary_patches import moe_utils as mu

    dim, rank, layers = 96, 4, 4
    launches = []
    decline = mwt._lora_b_decline

    class OnCard:
        device = torch.device("cuda", 0)

        def __init__(self, w):
            self.w = w

        def __getattr__(self, name):
            return getattr(self.w, name)

    class Torch:
        Tensor = OnCard

        def __getattr__(self, name):
            return getattr(torch, name)

    class Kernel:
        def __getitem__(self, grid):
            def launch(src, dst, rows, cols, stride_batch, stride_row, **options):
                launches.append((rows, cols))
                dst.copy_(src.as_strided((rows, rank, cols), (stride_row, stride_batch, 1)).permute(2, 1, 0))
            return launch

    monkeypatch.delenv("UNSLOTH_MOE_TRITON_TRANSPOSE", raising = False)
    monkeypatch.setattr(mwt, "torch", Torch())
    monkeypatch.setattr(mwt, "triton", SimpleNamespace(cdiv = lambda a, b: -(-a // b)))
    monkeypatch.setattr(mwt, "is_rocm_torch", lambda *a: rocm)
    monkeypatch.setattr(mwt, "is_cpp_fake_tensor", lambda w: False)
    monkeypatch.setattr(mwt, "_transpose_last2_kernel", Kernel(), raising = False)
    monkeypatch.setattr(mwt, "_lora_b_decline", lambda w, *shape: decline(OnCard(w), *shape))
    monkeypatch.setattr(torch.cuda, "device", lambda device: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: SimpleNamespace(gcnArchName = arch))

    weights = [torch.nn.Parameter(torch.randn(dim, rank * experts)) for _ in range(layers)]
    x = torch.randn(experts, 3, dim)
    for w in weights:
        b = mu._ExpertMajorGroupedOperand.apply(w, experts, rank, mu.LORA_B_LAYOUT_RANK_MAJOR)
        x = x + torch.bmm(torch.bmm(x, b.transpose(1, 2)).tanh(), b)
    x.sum().backward()
    assert launches == ([(dim, experts)] * layers + [(experts, dim)] * layers if launched else [])
