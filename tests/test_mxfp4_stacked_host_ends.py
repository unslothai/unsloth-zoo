# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""MXFP4 stacked experts: one host offset read per MoE layer, and the routed decode inside the chunk budget."""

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
    """Forward + backward of one layer; returns the output, dX and how often the expert ends were read to the host."""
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
    want_out, want_grad, _ = _step(module, x, idx, weight, monkeypatch, ends)   # one chunk (also warms up)
    monkeypatch.setattr(mse, "_chunk_bytes", lambda: 1)   # every expert is its own chunk
    out, grad, reads = _step(module, x, idx, weight, monkeypatch, ends)
    # gate_up and down, forward and backward, share the same counts: one read serves all four.
    assert reads == 1
    assert torch.equal(out, want_out) and torch.equal(grad, want_grad)
    # The eager knob reads once up front, as before.
    monkeypatch.setenv("UNSLOTH_MXFP4_EAGER_HOST_ENDS", "1")
    out, grad, reads = _step(module, x, idx, weight, monkeypatch, ends)
    assert reads == 1
    assert torch.equal(out, want_out) and torch.equal(grad, want_grad)


def test_host_ends_never_serve_other_counts():
    counts = torch.tensor([2, 0, 3, 1])
    cache = mse._HostEnds(counts)
    assert cache.read(counts) == [2, 2, 5, 6]
    # A replayed forward (activation checkpointing) or a saved-tensor hook copy is another tensor: read it fresh.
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
    # The routed decode holds rows * (dense + packed) bytes: a budget of only the dense rows must decline it.
    assert mse._active_grouped_mm(x, param, counts, torch.bfloat16, True, N, budget = rows * dense) is None
    assert engaged == []
    # With room for both it is taken.
    with pytest.raises(RuntimeError, match = "routed decode engaged"):
        mse._active_grouped_mm(x, param, counts, torch.bfloat16, True, N, budget = rows * (dense + packed))
    assert engaged == [1]
