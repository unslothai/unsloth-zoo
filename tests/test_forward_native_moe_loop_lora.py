# SPDX-License-Identifier: AGPL-3.0-only

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from unsloth_zoo.temporary_patches.moe_utils import forward_native_moe_loop


def _build_experts(num_experts, hidden, intermediate, transposed_storage):
    experts = nn.Module()
    experts.num_experts = num_experts
    if transposed_storage:
        # Qwen3-VL-MoE layout: (E, in, out) ready for grouped_mm
        experts.gate_up_proj = nn.Parameter(
            torch.randn(num_experts, hidden, 2 * intermediate, dtype=torch.float32)
        )
        experts.down_proj = nn.Parameter(
            torch.randn(num_experts, intermediate, hidden, dtype=torch.float32)
        )
    else:
        # Standard F.linear layout: (E, out, in).
        experts.gate_up_proj = nn.Parameter(
            torch.randn(num_experts, 2 * intermediate, hidden, dtype=torch.float32)
        )
        experts.down_proj = nn.Parameter(
            torch.randn(num_experts, hidden, intermediate, dtype=torch.float32)
        )
    experts.act_fn = F.silu
    return experts


def _build_lora_for(experts, rank, scaling):
    """Returns (first, second, scaling) tuples with first=(E, in, R) and second=(E, R, out)."""
    E = experts.num_experts
    if experts.gate_up_proj.shape[1] == 2 * (experts.down_proj.shape[1] if experts.down_proj.shape[1] != experts.gate_up_proj.shape[2] else experts.down_proj.shape[2]):
        pass
    if experts.gate_up_proj.shape[1] > experts.gate_up_proj.shape[2]:
        gate_up_in = experts.gate_up_proj.shape[2]
        gate_up_out = experts.gate_up_proj.shape[1]
    else:
        gate_up_in = experts.gate_up_proj.shape[1]
        gate_up_out = experts.gate_up_proj.shape[2]
    gate_up = (
        torch.randn(E, gate_up_in, rank, dtype=torch.float32),
        torch.randn(E, rank, gate_up_out, dtype=torch.float32),
        scaling,
    )

    if experts.down_proj.shape[1] > experts.down_proj.shape[2]:
        down_in = experts.down_proj.shape[2]
        down_out = experts.down_proj.shape[1]
    else:
        down_in = experts.down_proj.shape[1]
        down_out = experts.down_proj.shape[2]
    down = (
        torch.randn(E, down_in, rank, dtype=torch.float32),
        torch.randn(E, rank, down_out, dtype=torch.float32),
        scaling,
    )
    return gate_up, down


def _naive_forward(experts, hidden_states, top_k_index, top_k_weights, gate_up_lora, down_lora):
    E = experts.num_experts
    out = torch.zeros_like(hidden_states)
    expert_mask = F.one_hot(top_k_index, num_classes=E).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

    for ei_t in expert_hit:
        ei = ei_t.item()
        top_k_pos, token_idx = torch.where(expert_mask[ei])
        x = hidden_states[token_idx]

        gu_w = experts.gate_up_proj[ei]
        if gu_w.shape[-1] != x.shape[-1]:
            gu_w = gu_w.T
        gu = F.linear(x, gu_w)
        if gate_up_lora is not None:
            f, s, sc = gate_up_lora
            gu = gu + ((x @ f[ei]) @ s[ei]) * sc

        gate, up = gu.chunk(2, dim=-1)
        h = experts.act_fn(gate) * up

        d_w = experts.down_proj[ei]
        if d_w.shape[-1] != h.shape[-1]:
            d_w = d_w.T
        d = F.linear(h, d_w)
        if down_lora is not None:
            f, s, sc = down_lora
            d = d + ((h @ f[ei]) @ s[ei]) * sc

        d = d * top_k_weights[token_idx, top_k_pos, None]
        out.index_add_(0, token_idx, d.to(out.dtype))
    return out


@pytest.mark.parametrize("transposed_storage", [False, True],
                         ids=["canonical_storage", "transposed_storage"])
def test_forward_native_moe_loop_with_lora_matches_naive(transposed_storage):
    torch.manual_seed(0)
    num_experts = 4
    hidden = 32
    intermediate = 24
    rank = 4
    num_tokens = 7
    top_k = 2

    experts = _build_experts(num_experts, hidden, intermediate, transposed_storage)
    gate_up_lora, down_lora = _build_lora_for(experts, rank, scaling=2.0)

    experts._unsloth_lora_gate_up_proj = gate_up_lora
    experts._unsloth_lora_down_proj = down_lora

    hidden_states = torch.randn(num_tokens, hidden, dtype=torch.float32)
    top_k_index = torch.randint(0, num_experts, (num_tokens, top_k))
    top_k_weights = torch.softmax(torch.randn(num_tokens, top_k), dim=-1)

    out = forward_native_moe_loop(experts, hidden_states, top_k_index, top_k_weights)
    ref = _naive_forward(experts, hidden_states, top_k_index, top_k_weights,
                         gate_up_lora, down_lora)

    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("transposed_storage", [False, True],
                         ids=["canonical_storage", "transposed_storage"])
def test_forward_native_moe_loop_no_lora_matches_naive(transposed_storage):
    torch.manual_seed(1)
    num_experts = 3
    hidden = 16
    intermediate = 12
    num_tokens = 5
    top_k = 2

    experts = _build_experts(num_experts, hidden, intermediate, transposed_storage)
    hidden_states = torch.randn(num_tokens, hidden, dtype=torch.float32)
    top_k_index = torch.randint(0, num_experts, (num_tokens, top_k))
    top_k_weights = torch.softmax(torch.randn(num_tokens, top_k), dim=-1)

    out = forward_native_moe_loop(experts, hidden_states, top_k_index, top_k_weights)
    ref = _naive_forward(experts, hidden_states, top_k_index, top_k_weights,
                         None, None)

    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


def test_forward_native_moe_loop_square_dim_uses_grouped_mm_flag():
    """At square dims the shape cannot tell orientation, so _unsloth_grouped_mm_format must win."""
    torch.manual_seed(13)
    num_experts = 3
    dim = 16
    rank = 2
    num_tokens = 5
    top_k = 2

    intermediate = dim
    hidden = dim

    experts = nn.Module()
    experts.num_experts = num_experts
    experts.gate_up_proj = nn.Parameter(
        torch.randn(num_experts, hidden, 2 * intermediate, dtype=torch.float32)
    )
    experts.down_proj = nn.Parameter(
        torch.randn(num_experts, intermediate, hidden, dtype=torch.float32)
    )
    experts.act_fn = F.silu
    experts._unsloth_grouped_mm_format = True

    hidden_states = torch.randn(num_tokens, hidden, dtype=torch.float32)
    top_k_index = torch.randint(0, num_experts, (num_tokens, top_k))
    top_k_weights = torch.softmax(torch.randn(num_tokens, top_k), dim=-1)

    out = forward_native_moe_loop(experts, hidden_states, top_k_index, top_k_weights)

    # The reference transposes both weights regardless of shape.
    ref = torch.zeros_like(hidden_states)
    expert_mask = F.one_hot(top_k_index, num_classes=num_experts).permute(2, 1, 0)
    expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for ei_t in expert_hit:
        ei = ei_t.item()
        top_k_pos, token_idx = torch.where(expert_mask[ei])
        x = hidden_states[token_idx]
        gu = F.linear(x, experts.gate_up_proj[ei].T)
        g, u = gu.chunk(2, dim=-1)
        h = experts.act_fn(g) * u
        d = F.linear(h, experts.down_proj[ei].T)
        d = d * top_k_weights[token_idx, top_k_pos, None]
        ref.index_add_(0, token_idx, d.to(ref.dtype))

    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16],
                         ids=["fp32", "bf16", "fp16"])
def test_forward_native_moe_loop_lora_dtype_precast_no_loop_alloc(dtype):
    torch.manual_seed(2)
    num_experts = 3
    hidden = 16
    intermediate = 12
    rank = 2
    num_tokens = 6
    top_k = 2

    experts = _build_experts(num_experts, hidden, intermediate, False)
    gate_up_lora, down_lora = _build_lora_for(experts, rank, scaling=1.5)
    experts.gate_up_proj.data = experts.gate_up_proj.data.to(dtype)
    experts.down_proj.data = experts.down_proj.data.to(dtype)
    experts._unsloth_lora_gate_up_proj = (
        gate_up_lora[0].to(dtype), gate_up_lora[1].to(dtype), gate_up_lora[2],
    )
    experts._unsloth_lora_down_proj = (
        down_lora[0].to(dtype), down_lora[1].to(dtype), down_lora[2],
    )

    hidden_states = torch.randn(num_tokens, hidden, dtype=dtype)
    top_k_index = torch.randint(0, num_experts, (num_tokens, top_k))
    top_k_weights = torch.softmax(torch.randn(num_tokens, top_k), dim=-1).to(dtype)

    out = forward_native_moe_loop(experts, hidden_states, top_k_index, top_k_weights)
    assert out.dtype == dtype
    # Against float32: a 16-bit reference has rounding errors of its own, as large as those of the loop.
    experts.float()
    as_float = lambda lora: (lora[0].float(), lora[1].float(), lora[2])
    ref = _naive_forward(experts, hidden_states.float(), top_k_index, top_k_weights.float(),
                         as_float(experts._unsloth_lora_gate_up_proj),
                         as_float(experts._unsloth_lora_down_proj))
    assert (out.float() - ref).norm() <= (1e-5 if dtype == torch.float32 else 2e-2) * ref.norm()


class GptOssExperts(nn.Module):
    """Stock gpt-oss layout: (E, in, out) weights, biases, clamped swiglu."""

    def __init__(self, num_experts=4, hidden=16, intermediate=12):
        super().__init__()
        self.num_experts = num_experts
        self.alpha = 1.702
        self.limit = 7.0
        self.gate_up_proj = nn.Parameter(
            torch.randn(num_experts, hidden, 2 * intermediate) * 0.1)
        self.gate_up_proj_bias = nn.Parameter(
            torch.randn(num_experts, 2 * intermediate) * 0.1)
        self.down_proj = nn.Parameter(
            torch.randn(num_experts, intermediate, hidden) * 0.1)
        self.down_proj_bias = nn.Parameter(torch.randn(num_experts, hidden) * 0.1)
        self._unsloth_grouped_mm_format = True


def test_forward_native_moe_loop_gpt_oss_matches_naive():
    torch.manual_seed(0)
    num_experts, hidden, num_tokens, top_k = 4, 16, 8, 2
    experts = GptOssExperts(num_experts, hidden)
    hidden_states = torch.randn(num_tokens, hidden)
    top_k_index = torch.stack(
        [torch.randperm(num_experts)[:top_k] for _ in range(num_tokens)])
    top_k_weights = torch.softmax(torch.randn(num_tokens, top_k), dim=-1)

    out = forward_native_moe_loop(experts, hidden_states, top_k_index, top_k_weights)

    ref = torch.zeros_like(hidden_states)
    for t in range(num_tokens):
        for k in range(top_k):
            e = top_k_index[t, k].item()
            h = hidden_states[t] @ experts.gate_up_proj[e] + experts.gate_up_proj_bias[e]
            gate, up = h[::2], h[1::2]
            gate = gate.clamp(max=experts.limit)
            up = up.clamp(min=-experts.limit, max=experts.limit)
            inter = (up + 1.0) * (gate * torch.sigmoid(gate * experts.alpha))
            ref[t] += top_k_weights[t, k] * (
                inter @ experts.down_proj[e] + experts.down_proj_bias[e])
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)


class _InterleavedExperts(nn.Module):

    is_concatenated = False

    def __init__(self, num_experts, hidden, intermediate):
        super().__init__()
        self.num_experts = num_experts
        self.gate_up_proj = nn.Parameter(torch.randn(num_experts, 2 * intermediate, hidden))
        self.gate_up_proj_bias = nn.Parameter(torch.randn(num_experts, 2 * intermediate))
        self.down_proj = nn.Parameter(torch.randn(num_experts, hidden, intermediate))
        self.down_proj_bias = nn.Parameter(torch.randn(num_experts, hidden))
        self.act_fn = F.silu


def test_interleaved_non_gpt_oss_keeps_its_own_activation():
    torch.manual_seed(0)
    E, H, I, T, K = 4, 16, 8, 6, 2
    experts = _InterleavedExperts(E, H, I)
    x = torch.randn(T, H) * 4
    top_k_index = torch.stack([torch.randperm(E)[:K] for _ in range(T)])
    top_k_weights = torch.rand(T, K)
    with torch.no_grad():
        out = forward_native_moe_loop(experts, x, top_k_index, top_k_weights)
        ref = torch.zeros_like(x)
        for t in range(T):
            for k in range(K):
                e = int(top_k_index[t, k])
                gate_up = F.linear(x[t], experts.gate_up_proj[e], experts.gate_up_proj_bias[e])
                gate, up = gate_up[::2], gate_up[1::2]
                y = F.linear(F.silu(gate) * up, experts.down_proj[e], experts.down_proj_bias[e])
                ref[t] += y * top_k_weights[t, k]
    assert torch.allclose(out, ref, atol = 1e-4, rtol = 1e-4), (out - ref).abs().max()
