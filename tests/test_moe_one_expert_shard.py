# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""A ParamWrapper over a 3-D [1, ., .] expert stack (one expert per rank under expert parallel) is an expert stack,
not a plain 2-D LoRA: the grouped_mm extractor returns per-expert 3-D factors, and the layout stamp / legacy lora_B
repack see it. A 2-D parameter with num_experts == 1 keeps the plain Linear reading. CPU only."""

import pytest
import torch

from unsloth_zoo.temporary_patches import moe_utils


class _Wrapper:
    def __init__(self, param, A, B, num_experts = 1, parameter_name = "gate_up_proj"):
        self._param, self.num_experts, self.parameter_name = param, num_experts, parameter_name
        self.lora_A = {"default": torch.nn.Linear(A.shape[1], A.shape[0], bias = False)}
        self.lora_B = {"default": torch.nn.Linear(B.shape[1], B.shape[0], bias = False)}
        with torch.no_grad():
            self.lora_A["default"].weight.copy_(A)
            self.lora_B["default"].weight.copy_(B)

    def get_param(self):
        return self._param


H, OUT, R = 8, 12, 4


def _factors(seed = 0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(R, H, generator = g), torch.randn(OUT, R, generator = g)


def test_one_expert_stack_extracts_3d_factors():
    A, B = _factors()
    wrapper = _Wrapper(torch.zeros(1, H, OUT), A, B)
    first, second, scaling, n = moe_utils.extract_moe_lora_weights_for_grouped_mm(
        wrapper, A, B, 2.0, 1, input_dim = H, output_dim = OUT,
    )
    assert n == 1
    # the forward loop indexes first[expert] / second[expert]: a 2-D A.T would give one row instead
    assert first.dim() == 3 and second.dim() == 3, (first.shape, second.shape)
    assert tuple(first.shape) == (1, H, R) and tuple(second.shape) == (1, R, OUT)
    torch.testing.assert_close(first[0] @ second[0], (B @ A).T, rtol = 1e-6, atol = 1e-6)


def test_two_d_param_with_one_expert_keeps_the_linear_reading():
    A, B = _factors()
    wrapper = _Wrapper(torch.zeros(OUT, H), A, B)
    first, second, _, _ = moe_utils.extract_moe_lora_weights_for_grouped_mm(wrapper, A, B, 2.0, 1)
    assert first.dim() == 2 and torch.equal(first, A.T) and torch.equal(second, B.T)
    assert not moe_utils._is_one_expert_stack(wrapper, 1)
    assert moe_utils._is_one_expert_stack(_Wrapper(torch.zeros(1, H, OUT), A, B), 1)
    assert not moe_utils._is_one_expert_stack(_Wrapper(torch.zeros(2, H, OUT), A, B), 2)


def _peft_one_expert_model():
    peft = pytest.importorskip("peft")
    from peft import LoraConfig, get_peft_model

    class Experts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(torch.zeros(1, H, OUT))
            self.down_proj = torch.nn.Parameter(torch.zeros(1, OUT // 2, H))

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = Experts()

    try:
        return get_peft_model(
            Block(), LoraConfig(r = R, target_modules = [], target_parameters = ["experts.gate_up_proj", "experts.down_proj"])
        )
    except TypeError:
        pytest.skip(reason = f"peft {peft.__version__} has no target_parameters (added in 0.17)")


def test_layout_stamp_includes_a_one_expert_stack():
    model = _peft_one_expert_model()
    wrappers = [m for m in model.modules() if getattr(m, "parameter_name", None)]
    assert wrappers and all(int(getattr(m, "num_experts", 0)) == 1 for m in wrappers)
    detail = moe_utils.fused_expert_lora_layout(model)
    assert detail is not None, "a 1-expert 3-D stack was read as a plain 2-D LoRA"
    assert set(detail["parameters"]) == {"gate_up_proj", "down_proj"}, detail


def test_legacy_lora_b_repack_sees_a_one_expert_stack():
    model = _peft_one_expert_model()
    before = {
        m.parameter_name: m.lora_B["default"].weight.detach().clone()
        for m in model.modules() if getattr(m, "parameter_name", None)
    }
    config = {moe_utils.FUSED_EXPERT_LORA_LAYOUT_KEY: moe_utils.LORA_B_LAYOUT_GROUPED_BY_EXPERT}
    assert moe_utils.convert_legacy_lora_b(model, "default", config) == 2
    for m in model.modules():
        if getattr(m, "parameter_name", None):  # one expert: grouped_by_expert and rank_major are the same columns
            assert torch.equal(m.lora_B["default"].weight, before[m.parameter_name])


def test_one_expert_stack_layout_follows_the_process_layout(monkeypatch):
    # The stamp of a 1-expert shard must match a full stack's under the same forward, also under the legacy layout
    monkeypatch.setattr(moe_utils, "_wrapper_uses_separated_moe_lora", lambda *a, **k: True)
    monkeypatch.setattr(moe_utils, "_wrapper_forward_applies_stash", lambda *a, **k: None)
    monkeypatch.setattr(moe_utils, "_process_lora_b_layout", lambda: moe_utils.LORA_B_LAYOUT_GROUPED_BY_EXPERT)
    A, B = _factors()
    one = _Wrapper(torch.zeros(1, H, OUT), A, B)
    assert moe_utils.moe_lora_b_layout_for_wrapper(one, "default") == moe_utils.LORA_B_LAYOUT_GROUPED_BY_EXPERT
    flat = _Wrapper(torch.zeros(OUT, H), A, B)
    assert moe_utils.moe_lora_b_layout_for_wrapper(flat, "default") == moe_utils.LORA_B_LAYOUT_RANK_MAJOR
