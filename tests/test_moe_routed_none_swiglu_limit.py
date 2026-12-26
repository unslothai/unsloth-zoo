# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""BailingHybridExperts stores limit = None for swiglu limit 0."""

from types import SimpleNamespace

import pytest
import torch

routed = pytest.importorskip("unsloth_zoo.temporary_patches.moe_routed")


class _OwnGateExperts:
    _unsloth_own_apply_gate = True

    def __init__(self, limit):
        cuda = SimpleNamespace(type = "cuda")
        self.gate_up_proj = SimpleNamespace(data = SimpleNamespace(device = cuda))
        self.down_proj = SimpleNamespace(data = SimpleNamespace(device = cuda))
        self.act_fn = torch.nn.SiLU()
        self.limit = limit

    def _apply_gate(self, gate_up):
        gate, up = gate_up.chunk(2, dim = -1)
        return torch.nn.functional.silu(gate) * up


def _plan(monkeypatch, experts, E = 4, H = 16, I = 8):
    lut = torch.arange(16, dtype = torch.float32)
    tables = {id(experts.gate_up_proj): {"E": E, "N": 2 * I, "K": H, "lut": lut},
              id(experts.down_proj): {"E": E, "N": H, "K": I, "lut": lut}}
    monkeypatch.setattr(routed, "triton", routed.triton or SimpleNamespace())
    monkeypatch.setattr(routed, "_nf4_table", lambda param, device: dict(tables[id(param)]))
    monkeypatch.setattr(routed, "_is_input_major", lambda *args, **kwargs: False)
    return routed._build_stacked_nf4(experts, H)


def test_own_gate_experts_without_limit_build_a_plan(monkeypatch):
    state = _plan(monkeypatch, _OwnGateExperts(None))
    assert state is not None
    assert state["own_gate"] is True
    assert state["limit"] == 7.0 and state["alpha"] == 1.702


def test_set_limit_is_kept(monkeypatch):
    state = _plan(monkeypatch, _OwnGateExperts(5.5))
    assert state["limit"] == 5.5
