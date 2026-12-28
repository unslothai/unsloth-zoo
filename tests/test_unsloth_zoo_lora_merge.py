# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import numpy as np
import pytest
import torch

from unsloth_zoo.device_type import DEVICE_TYPE_TORCH
from unsloth_zoo.saving_utils import (
    LoraStats,
    _active_merge_device,
    _merge_lora,
    _merge_moe_down_proj_expert,
    _merge_moe_fused_down_proj_expert,
    _merge_moe_fused_gate_up_expert,
    _merge_moe_gate_expert,
    _merge_moe_up_expert,
)

# conftest sets UNSLOTH_ALLOW_CPU=1, so DEVICE_TYPE_TORCH says cuda without a GPU: probe torch.
gpu_available = (
    (hasattr(torch, "cuda") and torch.cuda.is_available())
    or (hasattr(torch, "xpu") and torch.xpu.is_available())
)

SEED = 1234


def _ls(lora_A: torch.Tensor, lora_B: torch.Tensor, alpha: float) -> LoraStats:
    return LoraStats(module=None, lora_A=lora_A, lora_B=lora_B, alpha=alpha)


# PEFT packs lora_A expert-slowest and lora_B expert-fastest.

def _peft_expert_lora_b(lora_B: torch.Tensor, expert_idx: int, num_experts: int) -> torch.Tensor:
    return lora_B.reshape(lora_B.shape[0], -1, num_experts)[:, :, expert_idx]


def _expert_slowest_lora_b(lora_B: torch.Tensor, expert_idx: int, rank_per: int) -> torch.Tensor:
    return lora_B[:, expert_idx * rank_per:(expert_idx + 1) * rank_per]


def test_active_merge_device_returns_string_on_gpu():
    if not gpu_available:
        pytest.skip("requires CUDA or XPU")
    assert _active_merge_device() == DEVICE_TYPE_TORCH


def test_active_merge_device_takes_no_args():
    import inspect
    sig = inspect.signature(_active_merge_device)
    assert len(sig.parameters) == 0, (
        f"expected no params; previous bug: helper took W and leaked W.device.index "
        f"across device types. got params: {sig.parameters}"
    )


def _ref_merge_lora(W: torch.Tensor, lora_A: torch.Tensor, lora_B: torch.Tensor,
                    alpha: float) -> torch.Tensor:
    return (W.to(torch.float32) +
            alpha * (lora_B.to(torch.float32) @ lora_A.to(torch.float32)))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_merge_lora_standard(dtype):
    torch.manual_seed(SEED)
    out_dim, in_dim, rank = 64, 32, 8
    alpha = 16.0
    W = torch.randn(out_dim, in_dim, dtype=dtype)
    lora_A = torch.randn(rank, in_dim, dtype=dtype) * 0.05
    lora_B = torch.randn(out_dim, rank, dtype=dtype) * 0.05
    expected = _ref_merge_lora(W, lora_A, lora_B, alpha)

    out = _merge_lora(W.clone(), _ls(lora_A, lora_B, alpha), name="test_layer")

    assert out.shape == expected.shape
    assert out.dtype == torch.float32
    tol = {torch.float32: 1e-5, torch.bfloat16: 5e-2, torch.float16: 5e-3}[dtype]
    torch.testing.assert_close(out.cpu().to(torch.float32),
                               expected.to(torch.float32), atol=tol, rtol=tol)


def test_merge_lora_moves_cpu_inputs_to_active_device():
    if not gpu_available:
        pytest.skip("requires CUDA or XPU")
    torch.manual_seed(SEED)
    W = torch.randn(64, 32, dtype=torch.bfloat16)
    lora_A = torch.randn(8, 32, dtype=torch.bfloat16) * 0.05
    lora_B = torch.randn(64, 8, dtype=torch.bfloat16) * 0.05
    out = _merge_lora(W.clone(), _ls(lora_A, lora_B, alpha=16.0), name="cpu_input")
    assert out.device.type == DEVICE_TYPE_TORCH, (
        f"expected merge result on {DEVICE_TYPE_TORCH} after _active_merge_device(), got {out.device}"
    )


def test_merge_lora_vocab_resize():
    torch.manual_seed(SEED)
    old_vocab, new_vocab, dim, rank = 100, 128, 32, 8
    alpha = 16.0
    W = torch.randn(old_vocab, dim, dtype=torch.bfloat16)
    lora_A = torch.randn(rank, dim, dtype=torch.bfloat16) * 0.05
    lora_B = torch.randn(new_vocab, rank, dtype=torch.bfloat16) * 0.05

    out = _merge_lora(W.clone(), _ls(lora_A, lora_B, alpha), name="vocab_resize")

    assert out.shape == (new_vocab, dim)
    assert out.dtype == torch.float32
    expected_old = (W.to(torch.float32) +
                    alpha * (lora_B[:old_vocab].to(torch.float32) @ lora_A.to(torch.float32)))
    expected_new = alpha * (lora_B[old_vocab:].to(torch.float32) @ lora_A.to(torch.float32))
    torch.testing.assert_close(out[:old_vocab].cpu(), expected_old, atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(out[old_vocab:].cpu(), expected_new, atol=5e-2, rtol=5e-2)


def test_merge_lora_raises_on_nonfinite():
    torch.manual_seed(SEED)
    W = torch.full((8, 4), float("inf"), dtype=torch.float32)
    lora_A = torch.zeros(2, 4, dtype=torch.float32)
    lora_B = torch.zeros(8, 2, dtype=torch.float32)
    with pytest.raises(ValueError, match="infinite elements"):
        _merge_lora(W, _ls(lora_A, lora_B, alpha=1.0), name="bad_layer")


def test_merge_lora_returns_W_when_lora_missing():
    W = torch.randn(8, 4)
    out = _merge_lora(W, _ls(None, None, alpha=1.0), name="no_lora")
    assert out is W


def test_merge_moe_gate_expert():
    torch.manual_seed(SEED)
    # num_experts != rank_per keeps axes distinct; large factors keep delta above atol.
    num_experts, rank_per, inter_dim, hidden_dim = 4, 3, 8, 12
    total_rank = num_experts * rank_per
    two_inter = 2 * inter_dim
    alpha = 8.0

    gate_W = torch.randn(inter_dim, hidden_dim, dtype=torch.bfloat16)
    lora_A = torch.randn(total_rank, two_inter, dtype=torch.bfloat16) * 0.5
    lora_B = torch.randn(hidden_dim, total_rank, dtype=torch.bfloat16) * 0.5
    expert_idx = 1
    out = _merge_moe_gate_expert(gate_W.clone(), _ls(lora_A, lora_B, alpha),
                                 expert_idx=expert_idx, num_experts=num_experts,
                                 output_dtype=torch.bfloat16)

    s, e = expert_idx * rank_per, (expert_idx + 1) * rank_per
    a_slice = lora_A[s:e].to(torch.float32)
    b_slice = _peft_expert_lora_b(lora_B, expert_idx, num_experts).to(torch.float32)
    gate_a = a_slice[:, :inter_dim]
    gate_delta = b_slice @ gate_a
    expected = gate_W.to(torch.float32) + alpha * gate_delta.T

    assert out.shape == gate_W.shape
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.to(torch.float32).cpu(), expected, atol=1e-1, rtol=1e-1)


def test_merge_moe_up_expert():
    torch.manual_seed(SEED)
    num_experts, rank_per, inter_dim, hidden_dim = 4, 3, 8, 12
    total_rank = num_experts * rank_per
    two_inter = 2 * inter_dim
    alpha = 8.0

    up_W = torch.randn(inter_dim, hidden_dim, dtype=torch.bfloat16)
    lora_A = torch.randn(total_rank, two_inter, dtype=torch.bfloat16) * 0.5
    lora_B = torch.randn(hidden_dim, total_rank, dtype=torch.bfloat16) * 0.5
    expert_idx = 2
    out = _merge_moe_up_expert(up_W.clone(), _ls(lora_A, lora_B, alpha),
                               expert_idx=expert_idx, num_experts=num_experts,
                               output_dtype=torch.bfloat16)

    s, e = expert_idx * rank_per, (expert_idx + 1) * rank_per
    a_slice = lora_A[s:e].to(torch.float32)
    b_slice = _peft_expert_lora_b(lora_B, expert_idx, num_experts).to(torch.float32)
    up_a = a_slice[:, inter_dim:]
    up_delta = b_slice @ up_a
    expected = up_W.to(torch.float32) + alpha * up_delta.T

    torch.testing.assert_close(out.to(torch.float32).cpu(), expected, atol=1e-1, rtol=1e-1)


def test_merge_moe_down_proj_expert():
    torch.manual_seed(SEED)
    num_experts, rank_per = 4, 3
    total_rank = num_experts * rank_per
    H, I = 12, 8
    alpha = 8.0

    down_W = torch.randn(H, I, dtype=torch.bfloat16)
    lora_A = torch.randn(total_rank, H, dtype=torch.bfloat16) * 0.5
    lora_B = torch.randn(I, total_rank, dtype=torch.bfloat16) * 0.5
    expert_idx = 3
    out = _merge_moe_down_proj_expert(down_W.clone(), _ls(lora_A, lora_B, alpha),
                                      expert_idx=expert_idx, num_experts=num_experts,
                                      output_dtype=torch.bfloat16)

    s, e = expert_idx * rank_per, (expert_idx + 1) * rank_per
    a_slice = lora_A[s:e].to(torch.float32)
    b_slice = _peft_expert_lora_b(lora_B, expert_idx, num_experts).to(torch.float32)
    delta = b_slice @ a_slice
    expected = down_W.to(torch.float32) + alpha * delta.T

    torch.testing.assert_close(out.to(torch.float32).cpu(), expected, atol=1e-1, rtol=1e-1)


@pytest.mark.parametrize("is_transposed", [True, False])
def test_merge_moe_fused_gate_up_expert(is_transposed):
    torch.manual_seed(SEED)
    num_experts, rank_per = 4, 3
    total_rank = num_experts * rank_per
    inter_dim, hidden_dim = 8, 12
    two_inter = 2 * inter_dim
    alpha = 8.0

    if is_transposed:
        gate_up_W = torch.randn(num_experts, hidden_dim, two_inter, dtype=torch.bfloat16)
        lora_A = torch.randn(total_rank, hidden_dim, dtype=torch.bfloat16) * 0.05
        lora_B = torch.randn(two_inter, total_rank, dtype=torch.bfloat16) * 0.05
    else:
        gate_up_W = torch.randn(num_experts, two_inter, hidden_dim, dtype=torch.bfloat16)
        lora_A = torch.randn(total_rank, hidden_dim, dtype=torch.bfloat16) * 0.05
        lora_B = torch.randn(two_inter, total_rank, dtype=torch.bfloat16) * 0.05

    out = _merge_moe_fused_gate_up_expert(
        gate_up_W.clone(), _ls(lora_A, lora_B, alpha),
        output_dtype=torch.bfloat16, is_transposed=is_transposed,
    )
    expected = gate_up_W.to(torch.float32).clone()
    for ei in range(num_experts):
        s, e = ei * rank_per, (ei + 1) * rank_per
        b_e = _peft_expert_lora_b(lora_B, ei, num_experts).to(torch.float32)
        delta = b_e @ lora_A[s:e].to(torch.float32)
        expected[ei] = expected[ei] + alpha * (delta.T if is_transposed else delta)

    torch.testing.assert_close(out.to(torch.float32).cpu(), expected, atol=1e-1, rtol=1e-1)


@pytest.mark.parametrize("is_transposed", [True, False])
def test_merge_moe_fused_down_proj_expert(is_transposed):
    torch.manual_seed(SEED)
    num_experts, rank_per = 4, 3
    total_rank = num_experts * rank_per
    H, I = 12, 8
    alpha = 8.0

    if is_transposed:
        down_W = torch.randn(num_experts, H, I, dtype=torch.bfloat16)
        lora_A = torch.randn(total_rank, H, dtype=torch.bfloat16) * 0.05
        lora_B = torch.randn(I, total_rank, dtype=torch.bfloat16) * 0.05
    else:
        down_W = torch.randn(num_experts, H, I, dtype=torch.bfloat16)
        lora_A = torch.randn(total_rank, I, dtype=torch.bfloat16) * 0.05
        lora_B = torch.randn(H, total_rank, dtype=torch.bfloat16) * 0.05

    out = _merge_moe_fused_down_proj_expert(
        down_W.clone(), _ls(lora_A, lora_B, alpha),
        output_dtype=torch.bfloat16, is_transposed=is_transposed,
    )
    expected = down_W.to(torch.float32).clone()
    for ei in range(num_experts):
        s, e = ei * rank_per, (ei + 1) * rank_per
        b_e = _peft_expert_lora_b(lora_B, ei, num_experts).to(torch.float32)
        delta = b_e @ lora_A[s:e].to(torch.float32)
        expected[ei] = expected[ei] + alpha * (delta.T if is_transposed else delta)

    torch.testing.assert_close(out.to(torch.float32).cpu(), expected, atol=1e-1, rtol=1e-1)


def test_merge_moe_gate_expert_standard_layout():
    torch.manual_seed(SEED)
    num_experts, rank_per, inter_dim, hidden_dim = 4, 3, 8, 12
    total_rank = num_experts * rank_per
    alpha = 8.0

    gate_W = torch.randn(inter_dim, hidden_dim, dtype=torch.bfloat16)
    lora_A = torch.randn(total_rank, hidden_dim,  dtype=torch.bfloat16) * 0.5
    lora_B = torch.randn(2 * inter_dim, total_rank, dtype=torch.bfloat16) * 0.5
    expert_idx = 1

    out = _merge_moe_gate_expert(
        gate_W.clone(), _ls(lora_A, lora_B, alpha),
        expert_idx=expert_idx, num_experts=num_experts,
        output_dtype=torch.bfloat16,
    )
    s, e = expert_idx * rank_per, (expert_idx + 1) * rank_per
    a_slice = lora_A[s:e].to(torch.float32)
    b_slice = _peft_expert_lora_b(lora_B, expert_idx, num_experts).to(torch.float32)
    delta = b_slice[:inter_dim, :] @ a_slice
    expected = gate_W.to(torch.float32) + alpha * delta
    torch.testing.assert_close(out.to(torch.float32).cpu(), expected, atol=1e-1, rtol=1e-1)


def test_merge_moe_up_expert_standard_layout():
    torch.manual_seed(SEED)
    num_experts, rank_per, inter_dim, hidden_dim = 4, 3, 8, 12
    total_rank = num_experts * rank_per
    alpha = 8.0

    up_W = torch.randn(inter_dim, hidden_dim, dtype=torch.bfloat16)
    lora_A = torch.randn(total_rank, hidden_dim,  dtype=torch.bfloat16) * 0.5
    lora_B = torch.randn(2 * inter_dim, total_rank, dtype=torch.bfloat16) * 0.5
    expert_idx = 2

    out = _merge_moe_up_expert(
        up_W.clone(), _ls(lora_A, lora_B, alpha),
        expert_idx=expert_idx, num_experts=num_experts,
        output_dtype=torch.bfloat16,
    )
    s, e = expert_idx * rank_per, (expert_idx + 1) * rank_per
    a_slice = lora_A[s:e].to(torch.float32)
    b_slice = _peft_expert_lora_b(lora_B, expert_idx, num_experts).to(torch.float32)
    delta = b_slice[inter_dim:, :] @ a_slice
    expected = up_W.to(torch.float32) + alpha * delta
    torch.testing.assert_close(out.to(torch.float32).cpu(), expected, atol=1e-1, rtol=1e-1)


def test_merge_moe_down_proj_expert_standard_layout():
    torch.manual_seed(SEED)
    num_experts, rank_per = 4, 3
    total_rank = num_experts * rank_per
    H, I = 12, 8
    alpha = 8.0

    down_W = torch.randn(H, I, dtype=torch.bfloat16)
    lora_A = torch.randn(total_rank, I, dtype=torch.bfloat16) * 0.5
    lora_B = torch.randn(H, total_rank, dtype=torch.bfloat16) * 0.5
    expert_idx = 3

    out = _merge_moe_down_proj_expert(
        down_W.clone(), _ls(lora_A, lora_B, alpha),
        expert_idx=expert_idx, num_experts=num_experts,
        output_dtype=torch.bfloat16,
    )
    s, e = expert_idx * rank_per, (expert_idx + 1) * rank_per
    a_slice = lora_A[s:e].to(torch.float32)
    b_slice = _peft_expert_lora_b(lora_B, expert_idx, num_experts).to(torch.float32)
    delta = b_slice @ a_slice
    expected = down_W.to(torch.float32) + alpha * delta
    torch.testing.assert_close(out.to(torch.float32).cpu(), expected, atol=1e-1, rtol=1e-1)


def test_moe_expert_merge_rejects_the_expert_slowest_reading():
    """float32 and a tight tolerance keep packing, not bf16 rounding, decisive."""
    torch.manual_seed(SEED)
    num_experts, rank_per = 4, 3
    total_rank = num_experts * rank_per
    inter_dim, hidden_dim = 8, 12
    two_inter = 2 * inter_dim
    alpha = 8.0

    gate_up_W = torch.randn(num_experts, two_inter, hidden_dim, dtype=torch.float32)
    lora_A = torch.randn(total_rank, hidden_dim, dtype=torch.float32) * 0.5
    lora_B = torch.randn(two_inter, total_rank, dtype=torch.float32) * 0.5

    out = _merge_moe_fused_gate_up_expert(
        gate_up_W.clone(), _ls(lora_A, lora_B, alpha),
        output_dtype=torch.float32, is_transposed=False,
    ).to(torch.float32).cpu()

    peft = gate_up_W.clone()
    old  = gate_up_W.clone()
    for ei in range(num_experts):
        a_e = lora_A[ei * rank_per:(ei + 1) * rank_per]
        peft[ei] += alpha * (_peft_expert_lora_b(lora_B, ei, num_experts) @ a_e)
        old[ei]  += alpha * (_expert_slowest_lora_b(lora_B, ei, rank_per) @ a_e)

    torch.testing.assert_close(out, peft, atol=1e-4, rtol=1e-4)

    separation = (peft - old).abs().max().item()
    assert separation > 1.0, (
        f"fixture is degenerate: the two lora_B readings differ by only {separation:.2e}, so "
        "this test would pass under either of them"
    )
    assert (out - old).abs().max().item() > 1.0, (
        "the merge reproduced the pre-fix expert-slowest reading of lora_B"
    )


@pytest.mark.parametrize("layout", ["rank_major", "grouped_by_expert"])
def test_moe_expert_merge_follows_the_layout_override(monkeypatch, layout):
    monkeypatch.setenv("UNSLOTH_MOE_LORA_B_LAYOUT", layout)
    torch.manual_seed(SEED)
    num_experts, rank_per, inter_dim, hidden_dim = 4, 3, 8, 12
    total_rank = num_experts * rank_per
    alpha = 8.0

    gate_W = torch.randn(inter_dim, hidden_dim, dtype=torch.float32)
    lora_A = torch.randn(total_rank, hidden_dim, dtype=torch.float32) * 0.5
    lora_B = torch.randn(2 * inter_dim, total_rank, dtype=torch.float32) * 0.5
    expert_idx = 1

    b_slice = (_peft_expert_lora_b(lora_B, expert_idx, num_experts) if layout == "rank_major"
               else _expert_slowest_lora_b(lora_B, expert_idx, rank_per))
    a_slice = lora_A[expert_idx * rank_per:(expert_idx + 1) * rank_per]

    for merge, base_W, expected_delta in (
        (_merge_moe_gate_expert, gate_W, b_slice[:inter_dim, :] @ a_slice),
        (_merge_moe_up_expert,   gate_W, b_slice[inter_dim:, :] @ a_slice),
    ):
        out = merge(
            base_W.clone(), _ls(lora_A, lora_B, alpha),
            expert_idx=expert_idx, num_experts=num_experts,
            output_dtype=torch.float32,
        ).to(torch.float32).cpu()
        torch.testing.assert_close(
            out, base_W + alpha * expected_delta, atol=1e-4, rtol=1e-4,
        )

    down_W = torch.randn(hidden_dim, inter_dim, dtype=torch.float32)
    down_A = torch.randn(total_rank, inter_dim, dtype=torch.float32) * 0.5
    down_B = torch.randn(hidden_dim, total_rank, dtype=torch.float32) * 0.5
    down_b = (_peft_expert_lora_b(down_B, expert_idx, num_experts) if layout == "rank_major"
              else _expert_slowest_lora_b(down_B, expert_idx, rank_per))
    down_out = _merge_moe_down_proj_expert(
        down_W.clone(), _ls(down_A, down_B, alpha),
        expert_idx=expert_idx, num_experts=num_experts,
        output_dtype=torch.float32,
    ).to(torch.float32).cpu()
    down_a = down_A[expert_idx * rank_per:(expert_idx + 1) * rank_per]
    torch.testing.assert_close(
        down_out, down_W + alpha * (down_b @ down_a), atol=1e-4, rtol=1e-4,
    )

    other = (_expert_slowest_lora_b(lora_B, expert_idx, rank_per) if layout == "rank_major"
             else _peft_expert_lora_b(lora_B, expert_idx, num_experts))
    assert (other - b_slice).abs().max().item() > 1e-3


def test_detect_moe_lora_layout_classifies_both_conventions():
    from unsloth_zoo.saving_utils import _detect_moe_lora_layout
    num_experts, r, out_dim, in_dim = 4, 4, 16, 12
    total_rank = num_experts * r
    A_swap = torch.empty(total_rank, out_dim)
    B_swap = torch.empty(in_dim,     total_rank)
    assert _detect_moe_lora_layout(A_swap, B_swap, num_experts, out_dim, in_dim) == ("swapped", r)
    A_std = torch.empty(total_rank, in_dim)
    B_std = torch.empty(out_dim,    total_rank)
    assert _detect_moe_lora_layout(A_std, B_std, num_experts, out_dim, in_dim) == ("standard", r)
    A_bad = torch.empty(total_rank, out_dim + 1)
    B_bad = torch.empty(in_dim,     total_rank)
    assert _detect_moe_lora_layout(A_bad, B_bad, num_experts, out_dim, in_dim)[0] == "unknown"
    assert _detect_moe_lora_layout(A_swap, B_swap, num_experts + 1, out_dim, in_dim)[0] == "unknown"


def test_moe_merge_fallback_counter_records_bad_layout():
    from unsloth_zoo.saving_utils import _MOE_MERGE_STATE, _reset_moe_merge_state
    _reset_moe_merge_state()
    num_experts, rank_per, inter_dim, hidden_dim = 4, 4, 8, 12
    total_rank = num_experts * rank_per
    gate_W = torch.randn(inter_dim, hidden_dim, dtype=torch.bfloat16)
    lora_A = torch.randn(total_rank, hidden_dim + 7, dtype=torch.bfloat16)
    lora_B = torch.randn(hidden_dim, total_rank,    dtype=torch.bfloat16)
    out = _merge_moe_gate_expert(
        gate_W.clone(), _ls(lora_A, lora_B, 1.0),
        expert_idx=0, num_experts=num_experts, output_dtype=torch.bfloat16,
    )
    torch.testing.assert_close(out.cpu(), gate_W)
    assert _MOE_MERGE_STATE["fallback"] >= 1
    assert _MOE_MERGE_STATE["first_error"] is not None
    assert _MOE_MERGE_STATE["first_error"]["role"] == "gate"
    _reset_moe_merge_state()


def test_resolve_num_experts_walks_base_layer_chain():
    from unsloth_zoo.saving_utils import _resolve_num_experts_from_lora_stats

    class Inner:
        num_experts = 128

    class Outer:
        base_layer = Inner()

    stats_inner_only = LoraStats(module=Inner(), lora_A=None, lora_B=None, alpha=1.0)
    assert _resolve_num_experts_from_lora_stats(stats_inner_only, fallback=-1) == 128

    stats_via_base_layer = LoraStats(module=Outer(), lora_A=None, lora_B=None, alpha=1.0)
    assert _resolve_num_experts_from_lora_stats(stats_via_base_layer, fallback=-1) == 128

    stats_none = LoraStats(module=None, lora_A=None, lora_B=None, alpha=1.0)
    assert _resolve_num_experts_from_lora_stats(stats_none, fallback=17) == 17
