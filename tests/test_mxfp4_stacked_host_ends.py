# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch
from torch import nn

import unsloth_zoo.mxfp4_stacked_experts as mse
from unsloth_zoo.packed_experts import quantize_experts_mxfp4, quantize_experts_nvfp4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
E, H, INTER, TOP_K, TOKENS = 8, 128, 64, 2, 48


@pytest.fixture(autouse = True)
def _dequantize_path(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_GEMM", "0")
    monkeypatch.setenv("UNSLOTH_PACKED_EXPERTS_FUSED", "0")
    monkeypatch.delenv("UNSLOTH_MXFP4_EAGER_HOST_ENDS", raising = False)
    monkeypatch.delenv("UNSLOTH_MOE_SELECTIVE_DEQUANT", raising = False)
    monkeypatch.setattr(mse, "_CHUNK_BUDGET", {})


def _module():
    module = mse.Mxfp4StackedExperts(E, H, INTER, nn.SiLU(), False, device = "cpu")
    g = torch.Generator().manual_seed(0)
    for name, shape in (("gate_up", (E, 2 * INTER, H)), ("down", (E, H, INTER))):
        q = quantize_experts_mxfp4(torch.randn(shape, generator = g) * 0.02, torch.bfloat16)
        getattr(module, f"{name}_blocks").data = q.data.clone()
        getattr(module, f"{name}_scales").data = q.mxfp4_scales.clone()
    module = module.finalize().to(DEVICE)
    idx = torch.stack([torch.randperm(E, generator = g)[:TOP_K] for _ in range(TOKENS)]).to(DEVICE)
    weight = torch.rand(TOKENS, TOP_K, generator = g).to(DEVICE)
    x = torch.randn(TOKENS, H, generator = g).to(DEVICE, torch.bfloat16)
    ends = torch.cumsum(torch.bincount(idx.reshape(-1).cpu(), minlength = E), 0).tolist()
    return module, idx, weight, x, ends


def _step(module, x, idx, weight, monkeypatch, ends):
    x = x.detach().clone().requires_grad_(True)
    reads = []
    real_tolist = torch.Tensor.tolist

    def counting_tolist(self):
        value = real_tolist(self)
        if self.dim() == 1 and value == ends:
            reads.append(tuple(self.shape))
        return value

    with monkeypatch.context() as m:
        m.setattr(torch.Tensor, "tolist", counting_tolist)
        out = module(x, idx, weight)
        out.float().square().sum().backward()
    return out.detach(), x.grad, len(reads)


def test_multi_chunk_layer_reads_the_expert_ends_once(monkeypatch):
    module, idx, weight, x, ends = _module()
    want_out, want_grad, _ = _step(module, x, idx, weight, monkeypatch, ends)
    monkeypatch.setattr(mse, "_chunk_bytes", lambda: 1)
    out, grad, reads = _step(module, x, idx, weight, monkeypatch, ends)
    # gate_up and down, forward and backward, share one read.
    assert reads == 1
    assert torch.equal(out, want_out) and torch.equal(grad, want_grad)
    monkeypatch.setenv("UNSLOTH_MXFP4_EAGER_HOST_ENDS", "1")
    out, grad, reads = _step(module, x, idx, weight, monkeypatch, ends)
    assert reads == 1
    assert torch.equal(out, want_out) and torch.equal(grad, want_grad)


@pytest.mark.parametrize("hooks", ["none", "detach", "offload"])
def test_saved_tensor_hooks_keep_one_read_per_layer(monkeypatch, hooks):
    # Offload-style hooks hand backward a new tensor object for the saved counts; the GEMM is stubbed.
    reads = []
    real_tolist = torch.Tensor.tolist

    def counting_tolist(self):
        reads.append(1)
        return real_tolist(self)

    def grouped(inputs, param, counts, ends, transpose, host_ends = None):
        assert mse._read_host_ends(counts, host_ends) == [2, 2, 5, 6]
        return inputs * 2

    monkeypatch.setattr(mse, "is_mxfp4_expert_param", lambda param: True)
    monkeypatch.setattr(mse, "_grouped", grouped)
    monkeypatch.setattr(torch.Tensor, "tolist", counting_tolist)
    pack, unpack = {
        "none": (lambda t: t, lambda t: t),
        "detach": (lambda t: t.detach(), lambda t: t),
        "offload": (lambda t: t.to("cpu", copy = True), lambda t: t.clone()),
    }[hooks]
    counts = torch.tensor([2, 0, 3, 1])
    x = torch.randn(6, 4, requires_grad = True)
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        host_ends = mse._HostEnds(counts)
        gate_up = mse.mxfp4_grouped_linear(x, None, counts, None, host_ends)
        out = mse.mxfp4_grouped_linear(gate_up, None, counts, None, host_ends)
    out.sum().backward()
    # gate_up and down, forward and backward, share one read.
    assert len(reads) == 1
    assert torch.equal(x.grad, torch.full_like(x, 4))


def test_host_ends_do_not_keep_the_counts_alive():
    # The autograd context owns the cache: a strong reference would pin counts that an offload hook let go.
    import gc
    import weakref
    counts = torch.tensor([2, 0, 3, 1])
    cache = mse._HostEnds(counts)
    assert cache.read(counts) == [2, 2, 5, 6]
    alive = weakref.ref(counts)
    del counts
    gc.collect()
    assert alive() is None
    assert cache.read(torch.tensor([1, 1, 1, 1])) == [1, 2, 3, 4]


def test_host_ends_never_serve_other_counts():
    counts = torch.tensor([2, 0, 3, 1])
    cache = mse._HostEnds(counts)
    assert cache.read(counts) == [2, 2, 5, 6]
    other = torch.tensor([1, 1, 1, 1])
    assert cache.read(other) == [1, 2, 3, 4]
    assert cache.read(counts.clone()) == [2, 2, 5, 6]
    assert cache.read(counts) is cache.ends


def test_routed_decode_counts_the_gathered_packed_bytes_against_the_budget(monkeypatch):
    E_, N, K = 16, 64, 128
    w = torch.randn((E_, N, K), generator = torch.Generator().manual_seed(0)) * 0.02
    param = quantize_experts_nvfp4(w.to(DEVICE), torch.bfloat16)
    rows = 2
    counts = torch.zeros(E_, dtype = torch.int64, device = DEVICE)
    counts[3] = counts[9] = 1
    x = torch.randn((rows, K), device = DEVICE, dtype = torch.bfloat16)
    dense = mse._expert_bytes(param, torch.bfloat16)
    packed = mse._packed_expert_bytes(param)
    assert packed > 0
    engaged = []

    def record(*args, **kwargs):
        engaged.append(1)
        raise RuntimeError("routed decode engaged")

    monkeypatch.setattr(mse, "_dequantize_experts_by_id", record)
    # Routed decode needs rows * (dense + packed) bytes: a dense-only budget must decline.
    assert mse._active_grouped_mm(x, param, counts, torch.bfloat16, True, N, budget = rows * dense) is None
    assert engaged == []
    with pytest.raises(RuntimeError, match = "routed decode engaged"):
        mse._active_grouped_mm(x, param, counts, torch.bfloat16, True, N, budget = rows * (dense + packed))
    assert engaged == [1]
