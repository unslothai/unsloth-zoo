# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A packed expert stack offload_layers evicted (its data an empty placeholder, its bytes in the swapper's host copy)
must survive a device move: HF Trainer calls model.to(torch.device("cuda")), which compares unequal to cuda:0, so
the stack's .to() took the rebuild path and the constructor refused the placeholder."""
import pytest
import torch
import torch.nn as nn

pe = pytest.importorskip("unsloth_zoo.packed_experts")

_QUANTIZE = ["quantize_experts_nvfp4", "quantize_experts_mxfp8", "quantize_experts_mxfp4"]


def _stack(quantize, device = "cpu"):
    w = torch.randn(2, 32, 64, generator = torch.Generator().manual_seed(0)).to(device)
    return getattr(pe, quantize)(w)


@pytest.mark.parametrize("quantize", _QUANTIZE)
def test_evicted_stack_stays_in_place_on_a_device_move(quantize):
    p = _stack(quantize)
    resident = p.data
    shape = p._original_shape
    # What BlockSwap's evict leaves: an empty placeholder on the card the slot lives on.
    p.data = torch.empty(0, dtype = resident.dtype, device = resident.device)
    assert p.to(torch.device("meta")) is p
    if isinstance(p, pe._PackedExpertParam):
        assert p.to(torch.device("cpu"), copy = True) is p
    m = nn.Module()
    m.w = p
    m.to(torch.device("meta"))
    assert m.w is p and p.numel() == 0 and p._original_shape == shape
    # Fetched back, it moves like any stack.
    p.data = resident
    moved = p.to(torch.device("meta"))
    assert type(moved) is type(p) and moved.device.type == "meta" and moved._original_shape == shape


class _Experts(nn.Module):
    def __init__(self, quantize):
        super().__init__()
        self.w = _stack(quantize, "cuda")
        self.lora = nn.Parameter(torch.zeros(64, device = "cuda"))

    def forward(self, x):
        d = self.w.dequantize(torch.float32)[0]
        return x + x[:, :d.shape[0]] @ d * 0.01 + self.lora


@pytest.mark.skipif(not torch.cuda.is_available(), reason = "BlockSwap eviction needs a CUDA device")
@pytest.mark.parametrize("quantize", _QUANTIZE)
def test_offloaded_stack_survives_model_to_bare_cuda(quantize):
    from unsloth_zoo.block_swap import BlockSwap
    torch.manual_seed(0)
    layers = nn.ModuleList([_Experts(quantize) for _ in range(4)])
    x = torch.randn(3, 64, device = "cuda")
    with torch.no_grad():
        want = x
        for layer in layers:
            want = layer(want)
    sw = BlockSwap(layers, [1, 2, 3], prefetch_depth = 1, device = "cuda")
    try:
        assert any(layer.w.numel() == 0 for layer in layers), "nothing evicted: the test proves nothing"
        layers.to(torch.device("cuda"))   # Trainer's model.to(args.device)
        with torch.no_grad():
            got = x
            for layer in layers:
                got = layer(got)
        torch.cuda.synchronize()
        assert torch.equal(got, want)
    finally:
        sw.remove()
