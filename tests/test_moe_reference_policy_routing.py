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

"""A reference forward with every expert adapter disabled takes the grouped path only when the policy forward
(adapters enabled, same train / eval mode) would too, so the two run the same expert kernels and agree bitwise at
LoRA B = 0. Training-time LoRA dropout and UNSLOTH_MOE_GROUPED_LORA=0 keep the policy on the per-expert loop, so the
reference stays there as well. Routing only: runs on CPU."""
import os

import pytest
import torch
import torch.nn as nn

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

peft = pytest.importorskip("peft")

from unsloth_zoo.temporary_patches import moe_grouped_modulelist as ML  # noqa: E402

H, I, E = 32, 48, 4


class _Expert(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(H, I, bias = False)
        self.up_proj = nn.Linear(H, I, bias = False)
        self.down_proj = nn.Linear(I, H, bias = False)


class _GptOssExperts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_projs = nn.ModuleList([nn.Linear(H, 2 * I) for _ in range(E)])
        self.down_projs = nn.ModuleList([nn.Linear(I, H) for _ in range(E)])


def _wrap(module, targets, dropout):
    cfg = peft.LoraConfig(r = 8, lora_alpha = 16, lora_dropout = dropout, target_modules = targets)
    module = peft.inject_adapter_in_model(cfg, module)
    for p in module.parameters():
        if p.dtype.is_floating_point:
            p.data = p.data.to(torch.bfloat16)
    for n, p in module.named_parameters():
        p.requires_grad_("lora_" in n)
    return module


def _set_disabled(lins, disabled):
    for m in lins:
        m.enable_adapters(not disabled)


def _modulelist():
    experts = _wrap(nn.ModuleList([_Expert() for _ in range(E)]), r".*\.(gate_proj|up_proj|down_proj)", 0.0)
    return experts


@pytest.mark.parametrize("dropout", [0.0, 0.1])
@pytest.mark.parametrize("training", [True, False])
def test_projs_lora_reference_follows_policy(dropout, training):
    experts = _wrap(nn.ModuleList([_Expert() for _ in range(E)]), r".*\.(gate_proj|up_proj|down_proj)", dropout)
    experts.train(training)
    projs = [ex.up_proj for ex in experts]
    policy = ML._projs_lora(projs)
    _set_disabled(projs, True)
    reference = ML._projs_lora(projs)
    policy_grouped = isinstance(policy, tuple)
    reference_grouped = reference is None
    assert policy_grouped == reference_grouped, (policy, reference)
    # Grouping is kept wherever it is safe: no dropout, or dropout in eval mode.
    assert policy_grouped == (dropout == 0.0 or not training)


@pytest.mark.parametrize("dropout", [0.0, 0.1])
@pytest.mark.parametrize("training", [True, False])
def test_gpt_oss_expert_lora_state_reference_follows_policy(dropout, training):
    gq = pytest.importorskip("unsloth_zoo.temporary_patches.gpt_oss_grouped_qlora")
    ex = _wrap(_GptOssExperts(), r".*(gate_up_projs|down_projs)\.\d+", dropout)
    ex.train(training)
    policy = gq.expert_lora_state(ex)
    _set_disabled(list(ex.gate_up_projs) + list(ex.down_projs), True)
    reference = gq.expert_lora_state(ex)
    assert isinstance(policy, dict) == (reference is None), (policy, reference)
    assert isinstance(policy, dict) == (dropout == 0.0 or not training)


def test_kill_switch_keeps_reference_on_loop(monkeypatch):
    experts = _modulelist()
    spec = ("gate_proj", "up_proj", "down_proj")
    dev, dt = torch.device("cpu"), torch.bfloat16
    monkeypatch.delenv("UNSLOTH_MOE_GROUPED_LORA", raising = False)
    assert isinstance(ML._experts_grouped_state(experts, spec, dev, dt), dict)
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_LORA", "0")
    policy = ML._experts_grouped_state(experts, spec, dev, dt)
    _set_disabled([getattr(ex, n) for ex in experts for n in spec], True)
    reference = ML._experts_grouped_state(experts, spec, dev, dt)
    assert isinstance(policy, str) and isinstance(reference, str), (policy, reference)
    # Without the switch every-adapter-disabled stays grouped on the base (no LoRA).
    monkeypatch.delenv("UNSLOTH_MOE_GROUPED_LORA")
    assert ML._experts_grouped_state(experts, spec, dev, dt) == {"gate": None, "up": None, "down": None}


def test_plain_experts_unaffected_by_kill_switch(monkeypatch):
    experts = nn.ModuleList([_Expert() for _ in range(E)]).to(torch.bfloat16).requires_grad_(False)
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_LORA", "0")
    spec = ("gate_proj", "up_proj", "down_proj")
    assert ML._experts_grouped_state(experts, spec, torch.device("cpu"), torch.bfloat16) \
        == {"gate": None, "up": None, "down": None}
