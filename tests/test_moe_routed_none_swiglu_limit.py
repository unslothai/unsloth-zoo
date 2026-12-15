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

"""Experts that own their gate may store `limit = None` (transformers' BailingHybridExperts: a per-layer swiglu
limit of 0 disables clipping). The stacked NF4 plan must not call float(None) on it: the 4-bit forward and the
LoRA step of every such model died with "float() argument must be ... not 'NoneType'"."""

from types import SimpleNamespace

import pytest
import torch

routed = pytest.importorskip("unsloth_zoo.temporary_patches.moe_routed")


class _OwnGateExperts:
    """BailingHybridExperts' shape of attributes: own _apply_gate, limit None when clipping is off."""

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
