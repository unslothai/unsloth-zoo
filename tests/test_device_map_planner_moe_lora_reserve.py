# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from unsloth_zoo import device_map_planner as dmp
from unsloth_zoo.device_map_planner import DeviceMapInfeasible, plan_block_swap

_GiB = 1024 ** 3
_HIDDEN, _WIDTH, _EXPERTS, _VOCAB = 2304, 1152, 128, 201024
_PATTERN = [0, 1, 1, 1, 1, 2, 3, 3, 3, 3, 3, 4, 3, 3, 3, 3, 3, 4, 1, 1, 1, 1, 1, 2]
# The planner's own NF4 sizes for unsloth/Inkling-2-Mini-unsloth-bnb-4bit.
_LAYER_BYTES = {0: 524398848, 1: 524408064, 2: 524493056, 3: 531485952, 4: 531570944}
_EMBED_BYTES, _HEAD_BYTES, _TOTAL_BYTES = 926323200, 921867264, 14681366656


class _Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.empty(_EXPERTS, 2 * _WIDTH, _HIDDEN, dtype = torch.bfloat16))
        self.down_proj = nn.Parameter(torch.empty(_EXPERTS, _HIDDEN, _WIDTH, dtype = torch.bfloat16))


class _Layer(nn.Module):
    def __init__(self, kind):
        super().__init__()
        # 78968 LoRA inputs + outputs per layer, as the real decoder has.
        self.attn = nn.ModuleList([nn.Linear(_HIDDEN, _HIDDEN, bias = False) for _ in range(17)])
        self.attn.append(nn.Linear(316, 316, bias = False))
        self.mlp = nn.Module()
        self.mlp.experts = _Experts()
        # A kind-specific size gives each kind its own signature and pool slots.
        self.extra = nn.Parameter(torch.empty(kind + 1, _HIDDEN))


class _MoE(nn.Module):
    _no_split_modules = ["_Layer"]

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size = _HIDDEN, vocab_size = _VOCAB, tie_word_embeddings = False)
        self.embed_tokens = nn.Embedding(_VOCAB, _HIDDEN, dtype = torch.bfloat16)
        self.layers = nn.ModuleList([_Layer(k) for k in _PATTERN])
        self.norm = nn.LayerNorm(_HIDDEN)
        self.lm_head = nn.Linear(_HIDDEN, _VOCAB, bias = False, dtype = torch.bfloat16)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head


class _Bnb4bit:

    def adjust_max_memory(self, max_memory):
        return {k: v * 90 // 100 for k, v in max_memory.items()}


def _nf4_sizes(model, hf_quantizer = None):
    # Real NF4 checkpoint bytes, not the bf16 placeholders' shapes.
    layers = {f"layers.{i}": _LAYER_BYTES[k] for i, k in enumerate(_PATTERN)}
    return {"": _TOTAL_BYTES, "layers": sum(layers.values()), **layers,
            "embed_tokens": _EMBED_BYTES, "lm_head": _HEAD_BYTES}


@pytest.fixture
def t4_moe(monkeypatch):
    monkeypatch.setattr(dmp, "_compute_module_sizes", _nf4_sizes)
    with torch.device("meta"):
        model = _MoE()
    return model, dict(model = model, hf_quantizer = _Bnb4bit(), max_memory = {0: int(14.41 * _GiB)},
                       offload_embedding = True)


# "0" is per-layout pools; "1" is the #3080 shared 3-slot pool.
_SWAPPED = {"1": {512: 13, 1024: 14}, "0": {512: 20, 1024: 21}}


@pytest.mark.parametrize("shared", ["1", "0"])
@pytest.mark.parametrize("seq_len", [512, 1024])
def test_auto_picks_a_count_for_moe_qlora_on_one_t4(t4_moe, monkeypatch, seq_len, shared):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_SHARED_SLOTS", shared)
    model, kw = t4_moe
    plan = plan_block_swap(seq_len = seq_len, **kw)
    assert 0 < plan.layers < plan.total_layers == 24
    assert plan.layers == _SWAPPED[shared][seq_len]
    assert plan.offload_embedding
    assert "adamw_8bit" in plan.describe().splitlines()[0]
    assert any("32-bit AdamW" in n for n in plan.notes)


def test_lora_state_is_charged_at_adamw_8bit_rates(t4_moe):
    model, kw = t4_moe
    from unsloth_zoo.block_swap import estimate_training_reserve_bytes, find_decoder_layers, lora_param_count
    params = lora_param_count(find_decoder_layers(model), 16)
    assert 420e6 < params < 430e6
    plan = plan_block_swap(seq_len = 1024, **kw)
    assert plan.reserve_bytes == estimate_training_reserve_bytes(
        model.config, 1024, 1, extra_bytes = params * 10 + params // 32
    )


def test_32bit_adamw_reserve_still_refuses(t4_moe, monkeypatch):
    # With 32-bit AdamW, per-layout pools fit no count but the shared pool does.
    model, kw = t4_moe
    from unsloth_zoo.block_swap import estimate_training_reserve_bytes, find_decoder_layers, lora_param_count
    params = lora_param_count(find_decoder_layers(model), 16)
    reserve = estimate_training_reserve_bytes(model.config, 1024, 1, extra_bytes = params * 20)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_SHARED_SLOTS", "0")
    with pytest.raises(DeviceMapInfeasible, match = "23 of 24"):
        plan_block_swap(seq_len = 1024, reserve_bytes = reserve, **kw)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_SHARED_SLOTS", "1")
    assert plan_block_swap(seq_len = 1024, reserve_bytes = reserve, **kw).layers == 23


def test_explicit_reserve_has_no_basis(t4_moe):
    model, kw = t4_moe
    plan = plan_block_swap(seq_len = 1024, reserve_bytes = 2 * _GiB, **kw)
    assert plan.reserve_basis == "" and "adamw_8bit" not in plan.describe()


def test_long_context_plans_for_dense_lora_when_expert_lora_fits_no_count(t4_moe, monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_SHARED_SLOTS", "0")
    model, kw = t4_moe
    from unsloth_zoo.block_swap import estimate_training_reserve_bytes, find_decoder_layers, lora_param_count
    layers = find_decoder_layers(model)
    full = lora_param_count(layers, 16)
    dense = lora_param_count(layers, 16, expert_stacks = False)
    assert 0 < dense < full // 10
    with pytest.raises(DeviceMapInfeasible):
        plan_block_swap(seq_len = 24576, reserve_bytes = estimate_training_reserve_bytes(
            model.config, 24576, 1, extra_bytes = full * 10 + full // 32), **kw)
    plan = plan_block_swap(seq_len = 24576, **kw)
    assert 0 < plan.layers < plan.total_layers
    assert plan.reserve_bytes == estimate_training_reserve_bytes(
        model.config, 24576, 1, extra_bytes = dense * 10 + dense // 32
    )
    assert "dense linears" in plan.describe().splitlines()[0]
    assert any("on every expert stack would need" in n for n in plan.notes)
    adamw = next(n for n in plan.notes if "32-bit AdamW" in n)
    assert f"{dense * 10 / _GiB:.2f} GiB more" in adamw and "expert stack" not in adamw


def test_short_context_keeps_the_expert_lora_reserve(t4_moe, monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_SHARED_SLOTS", "0")
    model, kw = t4_moe
    plan = plan_block_swap(seq_len = 1024, **kw)
    assert plan.layers == _SWAPPED["0"][1024]
    assert "dense linears" not in plan.describe()
    assert not any("would need" in n for n in plan.notes)


def test_explicit_reserve_never_falls_back(t4_moe, monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_SHARED_SLOTS", "0")
    model, kw = t4_moe
    with pytest.raises(DeviceMapInfeasible):
        plan_block_swap(seq_len = 8192, reserve_bytes = 13 * _GiB, **kw)


def test_host_cap_plans_for_dense_lora_before_refusing(t4_moe, monkeypatch):
    # A packed GGUF load has no disk tier, so swapped layers must fit host RAM.
    monkeypatch.setenv("UNSLOTH_OFFLOAD_SHARED_SLOTS", "0")
    model, kw = t4_moe
    full = plan_block_swap(seq_len = 1024, **kw)
    assert full.layers == _SWAPPED["0"][1024]
    capped = plan_block_swap(seq_len = 1024, max_host_bytes = 8 * _GiB, **kw)
    assert capped.layers < full.layers
    assert capped.swapped_bytes + (capped.embedding_bytes if capped.offload_embedding else 0) <= 8 * _GiB
    assert "dense linears" in capped.describe().splitlines()[0]
    assert any("host RAM the offload may use" in n for n in capped.notes)
    roomy = plan_block_swap(seq_len = 1024, max_host_bytes = 64 * _GiB, **kw)
    assert roomy.layers == full.layers and roomy.reserve_bytes == full.reserve_bytes


def test_host_cap_refuses_before_loading_when_nothing_fits(t4_moe, monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_SHARED_SLOTS", "0")
    model, kw = t4_moe
    with pytest.raises(DeviceMapInfeasible, match = "host RAM is available"):
        plan_block_swap(seq_len = 1024, max_host_bytes = 64 << 20, **kw)


def test_host_cap_counts_the_input_embedding(t4_moe, monkeypatch):
    # On 20 GiB only the embedding leaves, and a 0.5 GiB host cap cannot take it.
    monkeypatch.setenv("UNSLOTH_OFFLOAD_SHARED_SLOTS", "0")
    model, kw = t4_moe
    kw["max_memory"] = {0: 20 * _GiB}
    plan = plan_block_swap(seq_len = 512, **kw)
    assert plan.layers == 0 and plan.offload_embedding
    capped = plan_block_swap(seq_len = 512, max_host_bytes = _GiB // 2, **kw)
    assert capped.layers == 0 and not capped.offload_embedding
    assert "dense linears" in capped.describe().splitlines()[0]


def test_reserve_reads_the_planned_cards_architecture(t4_moe, monkeypatch):
    import unsloth_zoo.block_swap as bs
    model, kw = t4_moe
    seen = []
    monkeypatch.setattr(bs, "_flash_attention_backward", lambda device = None: seen.append(device) or False)
    plan_block_swap(seq_len = 1024, **kw)
    assert seen and set(seen) == {min(int(k) for k in kw["max_memory"])}


def _reserve_at_expert_rank(model, seq_len, rank):
    from unsloth_zoo.block_swap import estimate_training_reserve_bytes, find_decoder_layers, lora_param_count
    layers = find_decoder_layers(model)
    full = lora_param_count(layers, 16)
    dense = lora_param_count(layers, 16, expert_stacks = False)
    params = dense + (full - dense) * rank // 16
    return estimate_training_reserve_bytes(model.config, seq_len, 1, extra_bytes = params * 10 + params // 32)


def test_long_context_plans_a_lower_expert_rank_before_dropping_the_experts(t4_moe, monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_SHARED_SLOTS", "0")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_EXPERT_LORA_LOWER_RANK", "1")
    model, kw = t4_moe
    plan = plan_block_swap(seq_len = 24576, **kw)
    assert plan.expert_lora_rank in (8, 4)
    assert 0 < plan.layers < plan.total_layers
    assert plan.reserve_bytes == _reserve_at_expert_rank(model, 24576, plan.expert_lora_rank)
    if plan.expert_lora_rank == 4:
        with pytest.raises(DeviceMapInfeasible):
            plan_block_swap(seq_len = 24576, reserve_bytes = _reserve_at_expert_rank(model, 24576, 8), **kw)
    head = plan.describe().splitlines()[0]
    assert f"rank {plan.expert_lora_rank} on the expert stacks" in head and "dense linears" not in head
    assert any("rank 16 on every expert stack would need" in n and "planned for rank" in n for n in plan.notes)
    assert not any("32-bit AdamW" in n for n in plan.notes)


def test_no_lower_rank_fits_falls_back_to_the_dense_linears(t4_moe, monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_SHARED_SLOTS", "0")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_EXPERT_LORA_LOWER_RANK", "1")
    model, kw = t4_moe
    kw["max_memory"] = {0: int(10.3 * _GiB)}
    with pytest.raises(DeviceMapInfeasible):
        plan_block_swap(seq_len = 4096, reserve_bytes = _reserve_at_expert_rank(model, 4096, 4), **kw)
    plan = plan_block_swap(seq_len = 4096, **kw)
    assert plan.expert_lora_rank is None
    assert "dense linears" in plan.describe().splitlines()[0]


def test_host_cap_plans_a_lower_expert_rank_first(t4_moe, monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_SHARED_SLOTS", "0")
    monkeypatch.setenv("UNSLOTH_OFFLOAD_EXPERT_LORA_LOWER_RANK", "1")
    model, kw = t4_moe
    capped = plan_block_swap(seq_len = 1024, max_host_bytes = 8 * _GiB, **kw)
    assert capped.expert_lora_rank in (8, 4)
    assert capped.swapped_bytes + (capped.embedding_bytes if capped.offload_embedding else 0) <= 8 * _GiB
    assert any("host RAM the offload may use" in n and "planned for rank" in n for n in capped.notes)


def test_a_plan_that_fits_rank_16_carries_no_expert_rank(t4_moe, monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_SHARED_SLOTS", "0")
    model, kw = t4_moe
    plan = plan_block_swap(seq_len = 1024, **kw)
    assert plan.expert_lora_rank is None and plan.layers == _SWAPPED["0"][1024]
    assert plan_block_swap(seq_len = 1024, reserve_bytes = 2 * _GiB, **kw).expert_lora_rank is None


def test_lower_expert_rank_is_opt_in_and_the_note_says_how(t4_moe, monkeypatch):
    monkeypatch.setenv("UNSLOTH_OFFLOAD_SHARED_SLOTS", "0")
    monkeypatch.delenv("UNSLOTH_OFFLOAD_EXPERT_LORA_LOWER_RANK", raising = False)
    model, kw = t4_moe
    plan = plan_block_swap(seq_len = 24576, **kw)
    assert plan.expert_lora_rank is None
    assert "dense linears" in plan.describe().splitlines()[0]
    note = next(n for n in plan.notes if "expert stack would need" in n)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_EXPERT_LORA_LOWER_RANK", "1")
    opted = plan_block_swap(seq_len = 24576, **kw)
    assert f"at rank {opted.expert_lora_rank}, which fits" in note
    assert "UNSLOTH_OFFLOAD_EXPERT_LORA_LOWER_RANK=1" in note
