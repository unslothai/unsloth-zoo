# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""UNSLOTH_MOE_EXPERTS_QUANTIZE: quantize_moe_expert_stacks reports the stacks it left 16 bit and why, and an NF4 stack
whose forward routing raised is put back to 16 bit and not counted (a 4-bit stack under an unrouted forward)."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import unsloth_zoo.packed_experts as pe
from unsloth_zoo.temporary_patches import moe_utils_bnb4bit as mb


class _Experts(nn.Module):
    """transformers 5 fused experts layout: gate_up_proj (E, 2I, H), down_proj (E, H, I)."""

    def __init__(self, E, hidden, inter, device = "cpu"):
        super().__init__()
        g = torch.Generator().manual_seed(hidden)
        self.num_experts = E
        self.hidden_dim = hidden
        self.intermediate_dim = inter
        self.gate_up_proj = nn.Parameter(
            (torch.randn(E, 2 * inter, hidden, generator = g) * 0.05).to(device, torch.bfloat16), requires_grad = False
        )
        self.down_proj = nn.Parameter(
            (torch.randn(E, hidden, inter, generator = g) * 0.05).to(device, torch.bfloat16), requires_grad = False
        )
        self.act_fn = F.silu


_Experts.__name__ = "Qwen3MoeExperts"


def _bytes(experts):
    return sum(p.numel() * p.element_size() for p in (experts.gate_up_proj, experts.down_proj))


def test_summary_lists_stacks_left_16_bit():
    model = nn.ModuleDict({"aligned": _Experts(4, 128, 64), "odd": _Experts(4, 40, 64)})
    odd = _bytes(model["odd"])
    summary = {}
    assert pe.quantize_moe_expert_stacks(model, "nvfp4", summary = summary) == 2
    assert summary["converted"] == 2
    assert summary["dense"] == {"contraction dim not a multiple of 16": [2, odd]}
    assert summary["unrouted"] == []
    assert type(model["odd"].gate_up_proj) is nn.Parameter


_NO_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason = "real bitsandbytes NF4 needs a CUDA device")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks = _NO_CUDA)])
def test_nf4_stack_whose_routing_raises_stays_16_bit(monkeypatch, device):
    if device == "cpu":
        # bitsandbytes quantizes on the GPU; the stand-in below needs none.
        monkeypatch.setattr(pe, "_nf4_device_ok", lambda param: True, raising = False)
    model = nn.ModuleDict({"experts": _Experts(4, 128, 64, device)})
    experts = model["experts"]
    gate_up, down = experts.gate_up_proj, experts.down_proj

    def fake_nf4(value, dtype, module):
        return nn.Parameter(torch.zeros(value.numel() // 2, 1, dtype = torch.uint8, device = value.device),
                            requires_grad = False)

    def route(module):
        raise RuntimeError("cannot route this experts class")

    monkeypatch.setattr(pe, "_quantize_nf4_stack", fake_nf4)
    monkeypatch.setattr(mb, "_route_generic_bnb4bit_experts_class", route)
    summary = {}
    assert pe.quantize_moe_expert_stacks(model, "nf4", summary = summary) == 0
    assert experts.gate_up_proj is gate_up and experts.down_proj is down
    assert summary["dense"] == {"NF4 routing failed": [2, _bytes(experts)]}
    assert len(summary["unrouted"]) == 1 and "cannot route" in summary["unrouted"][0]


def _fake_nf4(value, dtype, module):
    # bitsandbytes also leaves its quant_state on the module it packs for.
    module.quant_state = object()
    return nn.Parameter(torch.zeros(value.numel() // 2, 1, dtype = torch.uint8, device = value.device),
                        requires_grad = False)


class _CustomForwardExperts(_Experts):
    """A dense forward of its own: neither an Unsloth forward nor the generic transformers one, so the router declines."""

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return hidden_states @ self.down_proj[0] @ self.gate_up_proj[0][: self.intermediate_dim]


def test_nf4_stack_whose_routing_declines_stays_16_bit(monkeypatch):
    monkeypatch.setattr(pe, "_nf4_device_ok", lambda param: True, raising = False)
    monkeypatch.setattr(pe, "_quantize_nf4_stack", _fake_nf4)
    model = nn.ModuleDict({"experts": _CustomForwardExperts(4, 128, 64)})
    experts = model["experts"]
    gate_up, down = experts.gate_up_proj, experts.down_proj
    x = torch.randn(3, 128, dtype = torch.bfloat16)
    want = experts(x, None, None)
    # The real router declines this forward by returning False, not by raising.
    assert mb._route_generic_bnb4bit_experts_class(experts) is False
    summary = {}
    assert pe.quantize_moe_expert_stacks(model, "nf4", summary = summary) == 0
    assert summary["converted"] == 0
    assert experts.gate_up_proj is gate_up and experts.down_proj is down
    assert "quant_state" not in experts.__dict__
    assert torch.equal(experts(x, None, None), want)
    assert summary["dense"] == {"NF4 routing failed": [2, _bytes(experts)]}
    assert len(summary["unrouted"]) == 1 and summary["unrouted"][0].startswith("experts: ")


def test_nf4_stack_under_an_unsloth_forward_is_counted(monkeypatch):
    monkeypatch.setattr(pe, "_nf4_device_ok", lambda param: True, raising = False)
    monkeypatch.setattr(pe, "_quantize_nf4_stack", _fake_nf4)

    class Handled(_Experts):
        def forward(self, hidden_states, top_k_index, top_k_weights):
            return hidden_states

    Handled.forward._unsloth_moe_forward = True
    model = nn.ModuleDict({"experts": Handled(4, 128, 64)})
    summary = {}
    assert pe.quantize_moe_expert_stacks(model, "nf4", summary = summary) == 2
    assert summary["dense"] == {} and summary["unrouted"] == []
    assert model["experts"].gate_up_proj.dtype == torch.uint8
