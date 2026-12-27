# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.


import types

import torch

from unsloth_zoo.temporary_patches import gpt_oss


def _lora_experts(merged = False, disabled = False):
    base = torch.nn.Module()
    wrapper = torch.nn.Module()
    wrapper.base_layer = base
    wrapper.lora_A = torch.nn.ModuleDict({"default": torch.nn.Linear(4, 1, bias = False)})
    wrapper.merged = merged
    wrapper.disable_adapters = disabled
    return wrapper


def _decode(monkeypatch, experts):
    unwrapped = []
    monkeypatch.setattr(gpt_oss, "_ogs_kernels", lambda: object())
    # Non-MXFP4 base params make the decode return None after the unwrap.
    monkeypatch.setattr(
        gpt_oss,
        "_unwrap_peft_experts",
        lambda e: unwrapped.append(e) or types.SimpleNamespace(gate_up_proj = None, down_proj = None),
    )
    layer = types.SimpleNamespace(experts = experts)
    with torch.no_grad():
        out = gpt_oss._mxfp4_ogs_decode(layer, torch.zeros(2, 4))
    return out, unwrapped


def test_active_expert_lora_skips_matmul_ogs(monkeypatch):
    out, unwrapped = _decode(monkeypatch, _lora_experts())
    assert out is None and unwrapped == []


def test_merged_or_disabled_lora_still_reaches_matmul_ogs(monkeypatch):
    for experts in (_lora_experts(merged = True), _lora_experts(disabled = True)):
        out, unwrapped = _decode(monkeypatch, experts)
        assert out is None and len(unwrapped) == 1
