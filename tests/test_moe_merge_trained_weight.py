# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""A live experts module's MERGED_WEIGHT_HOOK replaces the merged MoE expert weight by the one it trained with (CPU)."""

import pytest
import torch

from unsloth_zoo import saving_utils as SU
from unsloth_zoo.saving_utils import (
    LoraStats,
    _merge_moe_down_proj_expert,
    _merge_moe_fused_down_proj_expert,
    _merge_moe_fused_gate_up_expert,
    _merge_moe_gate_expert,
    _merge_moe_up_expert,
)

MERGED_WEIGHT_HOOK = "_unsloth_merged_weight"  # the name Unsloth sets; literal so the merge base runs this file too
E, r, I, H, ALPHA = 4, 2, 8, 12, 2.0


def _stats(A, B, hook = None, parameter_name = "gate_up_proj"):
    experts = torch.nn.Module()
    if hook is not None:
        experts.__dict__[MERGED_WEIGHT_HOOK] = hook
    stats = LoraStats(module = None, lora_A = A, lora_B = B, alpha = ALPHA)
    stats.parameter_name = parameter_name
    stats.experts_module = experts
    return stats


def _plain(A, B, parameter_name = "gate_up_proj"):
    stats = LoraStats(module = None, lora_A = A, lora_B = B, alpha = ALPHA)
    stats.parameter_name = parameter_name
    return stats


def _quantizing():
    calls = []

    def hook(name, merged, role, expert_idx = None):
        calls.append((name, role, expert_idx, tuple(merged.shape), merged.dtype))
        return (merged * 4).round() / 4  # a "quantized" merge, unlike the merge

    return hook, calls


def test_every_merge_helper_writes_the_hooks_weight_for_the_merge():
    torch.manual_seed(0)
    hook, calls = _quantizing()
    A, B = torch.randn(E * r, H), torch.randn(2 * I, E * r)
    for fn, role in ((_merge_moe_gate_expert, "gate"), (_merge_moe_up_expert, "up")):
        W = torch.randn(I, H)
        merged = fn(W.clone(), _plain(A, B), 1, E, torch.float32)
        out = fn(W.clone(), _stats(A, B, hook), 1, E, torch.float32)
        assert torch.equal(out, (merged * 4).round() / 4)
    Ad, Bd = torch.randn(E * r, I), torch.randn(H, E * r)
    W = torch.randn(H, I)
    merged = _merge_moe_down_proj_expert(W.clone(), _plain(Ad, Bd, "down_proj"), 2, E, torch.float32)
    out = _merge_moe_down_proj_expert(W.clone(), _stats(Ad, Bd, hook, "down_proj"), 2, E, torch.float32)
    assert torch.equal(out, (merged * 4).round() / 4)
    W = torch.randn(E, 2 * I, H)
    merged = _merge_moe_fused_gate_up_expert(W.clone(), _plain(A, B), torch.float32)
    out = _merge_moe_fused_gate_up_expert(W.clone(), _stats(A, B, hook), torch.float32)
    assert torch.equal(out, (merged * 4).round() / 4)
    W = torch.randn(E, H, I)
    Ad, Bd = torch.randn(E * r, I), torch.randn(H, E * r)
    merged = _merge_moe_fused_down_proj_expert(W.clone(), _plain(Ad, Bd, "down_proj"), torch.float32)
    out = _merge_moe_fused_down_proj_expert(W.clone(), _stats(Ad, Bd, hook, "down_proj"), torch.float32)
    assert torch.equal(out, (merged * 4).round() / 4)
    assert [c[:3] for c in calls] == [
        ("gate_up_proj", "gate", 1), ("gate_up_proj", "up", 1), ("down_proj", "down", 2),
        ("gate_up_proj", "gate_up", None), ("down_proj", "down", None),
    ]  # fmt: skip
    assert all(c[4] == torch.float32 for c in calls)  # the hook sees the float32 merge, before the output cast


def test_the_output_dtype_cast_follows_the_hook():
    torch.manual_seed(1)
    hook, _ = _quantizing()
    A, B = torch.randn(E * r, H), torch.randn(2 * I, E * r)
    W = torch.randn(E, 2 * I, H, dtype = torch.bfloat16)
    out = _merge_moe_fused_gate_up_expert(W.clone(), _stats(A, B, hook), torch.bfloat16)
    merged = _merge_moe_fused_gate_up_expert(W.clone(), _plain(A, B), torch.float32)
    assert out.dtype == torch.bfloat16 and torch.equal(out, ((merged * 4).round() / 4).to(torch.bfloat16))


def test_without_a_hook_or_when_it_declines_the_merge_is_kept():
    torch.manual_seed(2)
    A, B = torch.randn(E * r, H), torch.randn(2 * I, E * r)
    W = torch.randn(I, H)
    ref = _merge_moe_gate_expert(W.clone(), _plain(A, B), 2, E, torch.float32)
    for stats in (_stats(A, B), _stats(A, B, lambda *a, **k: None)):
        assert torch.equal(_merge_moe_gate_expert(W.clone(), stats, 2, E, torch.float32), ref)


def test_a_hook_that_refuses_stops_the_merge_instead_of_skipping_the_expert():
    """Raised out of the helper: a recorded fallback would write the checkpoint weight unmerged."""
    A, B = torch.randn(E * r, H), torch.randn(2 * I, E * r)

    def refuses(*args, **kwargs):
        raise RuntimeError("layout mismatch")

    before = dict(SU._MOE_MERGE_STATE)
    with pytest.raises(RuntimeError, match = "layout mismatch"):
        _merge_moe_gate_expert(torch.randn(I, H), _stats(A, B, refuses), 0, E, torch.float32)
    with pytest.raises(RuntimeError, match = "layout mismatch"):
        _merge_moe_fused_gate_up_expert(torch.randn(E, 2 * I, H), _stats(A, B, refuses), torch.float32)
    with pytest.raises(RuntimeError, match = "shape"):
        _merge_moe_gate_expert(torch.randn(I, H), _stats(A, B, lambda *a, **k: torch.zeros(I + 1, H)), 0, E, torch.float32)
    Ad, Bd = torch.randn(E * r, I), torch.randn(H, E * r)
    with pytest.raises(RuntimeError, match = "layout mismatch"):
        _merge_moe_down_proj_expert(torch.randn(H, I), _stats(Ad, Bd, refuses, "down_proj"), 0, E, torch.float32)
    with pytest.raises(RuntimeError, match = "layout mismatch"):
        _merge_moe_fused_down_proj_expert(torch.randn(E, H, I), _stats(Ad, Bd, refuses, "down_proj"), torch.float32)
    assert SU._MOE_MERGE_STATE.get("applied") == before.get("applied")
    assert SU._MOE_MERGE_STATE.get("fallback") == before.get("fallback")


def test_the_hook_name_is_exported_for_unsloth_to_check():
    assert getattr(SU, "MERGED_WEIGHT_HOOK", None) == MERGED_WEIGHT_HOOK
