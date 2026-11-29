# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""A live experts module's MERGE_BASE_HOOK sets the base the MoE expert LoRA merges onto (CPU)."""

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

MERGE_BASE_HOOK = "_unsloth_merge_base"  # the name Unsloth sets; kept literal so the merge base runs this file too
E, r, I, H, ALPHA = 4, 2, 8, 12, 2.0


class _Wrapper(torch.nn.Module):  # a PEFT ParamWrapper: the experts module sits below one or more base_layer links
    def __init__(self, base):
        super().__init__()
        self.base_layer = base


def _stats(A, B, hook = None, depth = 2, parameter_name = "gate_up_proj"):
    experts = torch.nn.Module()
    if hook is not None:
        experts.__dict__[MERGE_BASE_HOOK] = hook
    module = experts
    for _ in range(depth):
        module = _Wrapper(module)
    stats = LoraStats(module = module, lora_A = A, lora_B = B, alpha = ALPHA)
    stats.parameter_name = parameter_name
    return stats


def _b_expert(B, e):
    return B.reshape(B.shape[0], -1, E)[:, :, e]


def _calls():
    calls = []

    def hook(name, W, role, expert_idx = None):
        calls.append((name, role, expert_idx, tuple(W.shape)))
        return (W * 0.5).round(decimals = 1)  # a "rounded" base, unlike W

    return hook, calls


def test_per_expert_gate_up_and_down_merge_onto_the_hooks_base():
    torch.manual_seed(0)
    A, B = torch.randn(E * r, H), torch.randn(2 * I, E * r)
    hook, calls = _calls()
    for e in range(E):
        for role, fn, rows in (("gate", _merge_moe_gate_expert, slice(0, I)), ("up", _merge_moe_up_expert, slice(I, 2 * I))):
            W = torch.randn(I, H)
            out = fn(W.clone(), _stats(A, B, hook), e, E, torch.float32)
            delta = _b_expert(B, e)[rows] @ A[e * r : (e + 1) * r]
            torch.testing.assert_close(out.cpu(), hook("gate_up_proj", W, role) + ALPHA * delta, atol = 1e-5, rtol = 1e-5)
    A2, B2 = torch.randn(E * r, I), torch.randn(H, E * r)
    W = torch.randn(H, I)
    out = _merge_moe_down_proj_expert(W.clone(), _stats(A2, B2, hook, parameter_name = "down_proj"), 1, E, torch.float32)
    torch.testing.assert_close(out.cpu(), hook("down_proj", W, "down") + ALPHA * (_b_expert(B2, 1) @ A2[r : 2 * r]), atol = 1e-5, rtol = 1e-5)
    roles = {(c[0], c[1]) for c in calls}
    assert ("gate_up_proj", "gate") in roles and ("gate_up_proj", "up") in roles and ("down_proj", "down") in roles


def test_fused_stacks_merge_onto_the_hooks_base():
    torch.manual_seed(1)
    hook, calls = _calls()
    W = torch.randn(E, 2 * I, H)
    A, B = torch.randn(E * r, H), torch.randn(2 * I, E * r)
    plain = _merge_moe_fused_gate_up_expert(hook("gate_up_proj", W, "gate_up"), _stats(A, B), torch.float32)
    out = _merge_moe_fused_gate_up_expert(W.clone(), _stats(A, B, hook), torch.float32)
    assert torch.equal(out, plain)
    Wd = torch.randn(E, H, I)
    Ad, Bd = torch.randn(E * r, I), torch.randn(H, E * r)
    plain = _merge_moe_fused_down_proj_expert(hook("down_proj", Wd, "down"), _stats(Ad, Bd, parameter_name = "down_proj"), torch.float32)
    out = _merge_moe_fused_down_proj_expert(Wd.clone(), _stats(Ad, Bd, hook, parameter_name = "down_proj"), torch.float32)
    assert torch.equal(out, plain)
    assert ("gate_up_proj", "gate_up", None) in [c[:3] for c in calls]


def test_without_a_hook_or_when_it_declines_the_checkpoint_base_is_kept():
    torch.manual_seed(2)
    A, B = torch.randn(E * r, H), torch.randn(2 * I, E * r)
    W = torch.randn(I, H)
    ref = _merge_moe_gate_expert(W.clone(), LoraStats(module = None, lora_A = A, lora_B = B, alpha = ALPHA), 2, E, torch.float32)
    for stats in (_stats(A, B), _stats(A, B, lambda *a, **k: None)):
        assert torch.equal(_merge_moe_gate_expert(W.clone(), stats, 2, E, torch.float32), ref)


def test_a_hook_that_cannot_map_its_stack_stops_the_merge():
    """Raised, not recorded as a skipped expert: a fallback would write the checkpoint base unmerged."""
    A, B = torch.randn(E * r, H), torch.randn(2 * I, E * r)
    W = torch.randn(I, H)

    def refuses(*args, **kwargs):
        raise RuntimeError("layout mismatch")

    with pytest.raises(RuntimeError, match = "layout mismatch"):
        _merge_moe_gate_expert(W.clone(), _stats(A, B, refuses), 0, E, torch.float32)
    with pytest.raises(RuntimeError, match = "shape"):
        _merge_moe_gate_expert(W.clone(), _stats(A, B, lambda *a, **k: torch.zeros(I + 1, H)), 0, E, torch.float32)
    with pytest.raises(RuntimeError, match = "layout mismatch"):
        _merge_moe_fused_gate_up_expert(torch.randn(E, 2 * I, H), _stats(A, B, refuses), torch.float32)


def test_the_hook_name_is_exported_for_unsloth_to_check():
    assert getattr(SU, "MERGE_BASE_HOOK", None) == MERGE_BASE_HOOK


def test_chained_expert_wrappers_keep_their_experts_module():
    """LoRA on gate_up_proj and down_proj nests one ParamWrapper in the other; the outer one gets no `.module`, so
    without `experts_module` its merge could not find the experts module's hook."""
    peft = pytest.importorskip("peft")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.GptOssConfig(
        vocab_size = 64, hidden_size = 32, intermediate_size = 32, num_hidden_layers = 1, num_attention_heads = 2,
        num_key_value_heads = 1, head_dim = 16, num_local_experts = 2, num_experts_per_tok = 1,
        layer_types = ["full_attention"],
    )
    model = transformers.AutoModelForCausalLM.from_config(cfg)
    model = peft.get_peft_model(model, peft.LoraConfig(
        r = 2, target_modules = ["q_proj"], target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
    ))
    experts = next(m for m in model.modules() if type(m).__name__ == "GptOssExperts")
    lora_weights, _ = SU.create_lora_statistics(model, return_state_dict = False)
    stats = [s for s in lora_weights.values() if getattr(s, "parameter_name", None)]
    assert {s.parameter_name for s in stats} == {"gate_up_proj", "down_proj"}
    assert all(s.experts_module is experts for s in stats)
    assert any(s.module is None for s in stats)  # the outer wrapper: why experts_module is needed


def test_the_hooks_live_tensor_is_never_modified_by_the_merge(monkeypatch):
    """The hook may return the live float32 stack itself; the in-place fused merge must not write into it (a merge
    on the stack's own device in its own dtype makes no copy of its own)."""
    monkeypatch.setattr(SU, "_active_merge_device", lambda: "cpu")
    torch.manual_seed(4)
    live = torch.randn(E, 2 * I, H)
    keep = live.clone()
    A, B = torch.randn(E * r, H), torch.randn(2 * I, E * r)
    stats = _stats(A, B, lambda *a, **k: live)
    first = _merge_moe_fused_gate_up_expert(live.clone(), stats, torch.float32)
    second = _merge_moe_fused_gate_up_expert(live.clone(), stats, torch.float32)
    assert torch.equal(live, keep)
    assert torch.equal(first, second)
    Ws = torch.randn(I, H)
    live2 = Ws * 0.5
    keep2 = live2.clone()
    _merge_moe_gate_expert(Ws, _stats(A, B, lambda *a, **k: live2), 0, E, torch.float32)
    assert torch.equal(live2, keep2)
