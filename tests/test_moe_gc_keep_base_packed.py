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

"""Packed expert stacks (NVFP4 / MXFP8 here; GGUF stacks take the same path) under Unsloth gradient checkpointing:
the replay reuses the first pass's base outputs (moe_gc_keep_base.kept_packed_mm), with bitwise equal gradients."""

import pytest
import torch
import torch.nn as nn

import unsloth_zoo.gradient_checkpointing as GC
import unsloth_zoo.packed_experts as PE
from unsloth_zoo.packed_experts import quantize_experts_mxfp8, quantize_experts_nvfp4
from unsloth_zoo.temporary_patches import moe_gc_keep_base as KB
from unsloth_zoo.temporary_patches import moe_utils as MU

QUANTIZE = {"nvfp4": quantize_experts_nvfp4, "mxfp8": quantize_experts_mxfp8}


@pytest.fixture
def device(monkeypatch):
    if torch.cuda.is_available() and MU._check_torch_grouped_mm_supported():
        return "cuda"
    try:
        torch._grouped_mm(torch.randn(4, 32), torch.randn(2, 32, 16), offs = torch.tensor([2, 4], dtype = torch.int32))
    except Exception:
        pytest.skip("no torch._grouped_mm on this host")
    monkeypatch.setattr(MU, "_TORCH_GROUPED_MM_SUPPORTED", True)
    return "cpu"


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for name in ("UNSLOTH_MOE_GC_KEEP_BASE", "UNSLOTH_MOE_GC_KEEP_BASE_MB", "UNSLOTH_MOE_GROUPED_TRITON"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_PACKED_EXPERTS_FUSED", "0")
    monkeypatch.setenv("UNSLOTH_MOE_LORA_FOLD", "0")
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE_MB", "64")
    MU._TRITON_GROUPED_MM_POLICY.clear()
    KB.KEEP_BASE_STATS.clear()
    KB._ORDER.clear()
    yield
    MU._TRITON_GROUPED_MM_POLICY.clear()
    assert getattr(GC._GC_ROUTING_TLS, "frame", None) is None


class Experts(nn.Module):
    def __init__(self, fmt, device, E, H, I, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.gate_up_proj = QUANTIZE[fmt]((torch.randn(E, 2 * I, H, generator = g) * H ** -0.5).to(device), torch.bfloat16)
        self.down_proj = QUANTIZE[fmt]((torch.randn(E, H, I, generator = g) * I ** -0.5).to(device), torch.bfloat16)
        self.num_experts = E
        self.act_fn = nn.SiLU()


class Layer(nn.Module):
    def __init__(self, fmt, device, E = 4, H = 128, I = 64, k = 2, r = 8, seed = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed + 10)
        self.router = nn.Linear(H, E, bias = False).to(device, torch.bfloat16)
        with torch.no_grad():
            self.router.weight.copy_(torch.randn(E, H, generator = g) * H ** -0.5)
        self.experts = Experts(fmt, device, E, H, I, seed)
        self.k = k
        mk = lambda *s: nn.Parameter((torch.randn(*s, generator = g) * 0.05).to(device))
        self.gu = nn.ParameterList([mk(E, H, r), mk(E, r, 2 * I)])
        self.dn = nn.ParameterList([mk(E, I, r), mk(E, r, H)])

    def forward(self, x):
        w, idx = torch.topk(torch.softmax(self.router(x).float(), -1), self.k, -1)
        w = (w / w.sum(-1, keepdim = True)).to(x.dtype)
        for name, lora in (("gate_up_proj", self.gu), ("down_proj", self.dn)):
            setattr(self.experts, MU.moe_lora_stash_name(name), (lora[0], lora[1], 2.0))
        return x + MU.forward_moe_backend(self.experts, x, idx, w)


def _step(layers, x0):
    for p in layers.parameters():
        p.grad = None
    x = x0.detach().clone().requires_grad_(True)
    h = x
    for layer in layers:
        h = GC.Unsloth_Gradient_Checkpointer.apply(layer, h)
    loss = (h.float() ** 2).mean()
    loss.backward()
    return loss.detach(), x.grad.clone(), [p.grad.clone() for p in layers.parameters() if p.grad is not None]


@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp8"])
def test_packed_replay_reuses_the_first_pass_bitwise(monkeypatch, device, fmt):
    layers = nn.ModuleList([Layer(fmt, device, seed = 0), Layer(fmt, device, seed = 1)]).train()
    assert PE.is_new_packed_expert_param(layers[0].experts.gate_up_proj)
    x0 = (torch.randn(48, 128, generator = torch.Generator().manual_seed(5)) * 0.5).to(device, torch.bfloat16)
    calls = []
    real = PE.packed_expert_grouped_linear
    monkeypatch.setattr(PE, "packed_expert_grouped_linear", lambda *a, **k: calls.append(torch.is_grad_enabled()) or real(*a, **k))
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "0")
    off = _step(layers, x0)
    calls_off = list(calls)
    calls.clear()
    assert KB.KEEP_BASE_STATS["stored"] == 0
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "1")
    on = _step(layers, x0)
    assert torch.equal(on[0], off[0]) and torch.equal(on[1], off[1])
    assert len(on[2]) == len(off[2]) == 2 * (1 + 4)
    for a, b in zip(on[2], off[2]):
        assert torch.equal(a, b)
    assert KB.KEEP_BASE_STATS["stored"] == 4 and KB.KEEP_BASE_STATS["reused"] == 4
    # Off: the first pass (no grad) and the replay (grad) each run the base GEMM, dX inside the op's backward.
    # On: the replay takes the kept output; dX runs as an explicit no-grad call.
    assert calls_off.count(True) == 4 and calls_off.count(False) == 4
    assert calls.count(True) == 0 and calls.count(False) == 8


@pytest.mark.parametrize("fmt", ["nvfp4"])
def test_packed_budget_evicts_and_stays_exact(monkeypatch, device, fmt):
    layers = nn.ModuleList([Layer(fmt, device, seed = s) for s in range(3)]).train()
    x0 = (torch.randn(48, 128, generator = torch.Generator().manual_seed(5)) * 0.5).to(device, torch.bfloat16)
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "0")
    off = _step(layers, x0)
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE", "1")
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE_MB", str(40 * 1024 / 2**20))   # room for about one layer's outputs
    on = _step(layers, x0)
    assert KB.KEEP_BASE_STATS["evicted"] > 0 and KB.KEEP_BASE_STATS["missing"] > 0 and KB.KEEP_BASE_STATS["reused"] > 0
    assert torch.equal(on[1], off[1])
    for a, b in zip(on[2], off[2]):
        assert torch.equal(a, b)
