# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Selective dequant must match the full-stack path bit for bit."""
import os

import pytest
import torch
import torch.nn as nn

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

bnb = pytest.importorskip("bitsandbytes")
from bitsandbytes.nn import Params4bit

import unsloth_zoo.temporary_patches.moe_utils as mu

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
E, H, I, TOP_K, RANK = 16, 128, 64, 2, 4


def _quantized(shape, nested):
    w = torch.randn(*shape, dtype = torch.bfloat16) * 0.05
    p = Params4bit(w, requires_grad = False, quant_type = "nf4", compress_statistics = nested).to(DEVICE)
    p._original_shape = torch.Size(shape)
    return p


class _Experts(nn.Module):
    def __init__(self, nested):
        super().__init__()
        self.num_experts = E
        # gate_up: 256 absmax blocks per expert (nested blocks align); down: 128 (they straddle).
        self.gate_up_proj = _quantized((E, 2 * I, H), nested)
        self.down_proj = _quantized((E, H, I), nested)
        self.act_fn = nn.SiLU()


@pytest.fixture(autouse = True)
def _env(monkeypatch):
    # Pin the dequant path: the fused NF4 GEMM dequantizes nothing.
    for key in ("UNSLOTH_MOE_SELECTIVE_DEQUANT", "UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", "UNSLOTH_MOE_RECOMPUTE"):
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setenv("UNSLOTH_MOE_NF4_FUSED", "0")   # unset is fused auto on sm120
    if DEVICE == "cpu":
        monkeypatch.setattr(mu, "_check_torch_grouped_mm_supported", lambda: True)
        monkeypatch.setattr(mu, "_transposed_view_grouped_mm_is_safe", lambda: True)
    for key in mu.SELECTIVE_DEQUANT_STATS:
        mu.SELECTIVE_DEQUANT_STATS[key] = 0


@pytest.mark.parametrize("nested", [False, True])
def test_subset_dequant_matches_full_stack(nested, monkeypatch):
    torch.manual_seed(0)
    experts = _Experts(nested)
    for param in (experts.gate_up_proj, experts.down_proj):
        full = mu._get_base_weight(param, torch.bfloat16)
        for ids in (torch.tensor([7], device = DEVICE), torch.tensor([1, 4, 5, 11, 15], device = DEVICE), slice(2, 9)):
            sub = mu._get_base_weight(param, torch.bfloat16, experts = ids)
            assert torch.equal(sub, full[ids])
        monkeypatch.setattr(mu, "_SELECTIVE_GATHER_MIN", 1)   # several pieces decoded into one output
        ids = torch.tensor([0, 2, 3, 6, 8, 9, 10, 12, 13, 15], device = DEVICE)
        assert torch.equal(mu._get_base_weight(param, torch.bfloat16, experts = ids), full[ids])
        monkeypatch.setattr(mu, "_SELECTIVE_GATHER_MIN", 32)


@pytest.mark.parametrize("width", [128, 36])
def test_native_loop_fused_4bit_experts(width):
    # Width 36 shares quantization blocks across experts.
    torch.manual_seed(0)
    for out in (2 * width, width):
        param = _quantized((E, width, out), nested = True)
        full = bnb.functional.dequantize_4bit(param.data, param.quant_state)
        for expert in (0, 5, E - 1):
            weight = mu._loop_expert_weight(param, expert, torch.bfloat16)
            torch.testing.assert_close(weight, full[expert], rtol = 0, atol = 0)


def _run(experts, hidden, top_k_index, top_k_weights, lora, monkeypatch):
    stash = {
        name: (first.detach().clone().requires_grad_(), second.detach().clone().requires_grad_(), 2.0)
        for name, (first, second) in lora.items()
    }
    monkeypatch.setattr(mu, "take_moe_lora_stash", lambda module, name: stash.get(name))
    hidden = hidden.detach().clone().requires_grad_()
    weights = top_k_weights.detach().clone().requires_grad_()
    out = mu.forward_native_grouped_mm(experts, hidden, top_k_index, weights)
    out.float().square().sum().backward()
    grads = [hidden.grad, weights.grad] + [t.grad for name in sorted(stash) for t in stash[name][:2]]
    return out.detach(), grads


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("mode", ["selective", "chunked", "selective_chunked"])
def test_forward_and_grads_match_full_stack(nested, mode, monkeypatch):
    torch.manual_seed(0)
    experts = _Experts(nested)
    T = 24
    hidden = torch.randn(T, H, dtype = torch.bfloat16, device = DEVICE)
    # Routed experts have gaps, so the compact map is not a prefix.
    pool = torch.tensor([0, 3, 4, 9, 10, 14], device = DEVICE)
    top_k_index = pool[torch.stack([torch.randperm(6, device = DEVICE)[:TOP_K] for _ in range(T)])]
    top_k_weights = torch.rand(T, TOP_K, dtype = torch.bfloat16, device = DEVICE)
    lora = {
        "gate_up_proj": (torch.randn(E, H, RANK, device = DEVICE) * 0.1, torch.randn(E, RANK, 2 * I, device = DEVICE) * 0.1),
        "down_proj": (torch.randn(E, I, RANK, device = DEVICE) * 0.1, torch.randn(E, RANK, H, device = DEVICE) * 0.1),
    }

    base_out, base_grads = _run(experts, hidden, top_k_index, top_k_weights, lora, monkeypatch)
    assert mu.SELECTIVE_DEQUANT_STATS["dequant_calls"] == 0

    if mode in ("selective", "selective_chunked"):
        monkeypatch.setenv("UNSLOTH_MOE_SELECTIVE_DEQUANT", "1")
    if mode in ("chunked", "selective_chunked"):
        monkeypatch.setenv("UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", "4")
    out, grads = _run(experts, hidden, top_k_index, top_k_weights, lora, monkeypatch)

    assert torch.equal(out, base_out)
    for got, want in zip(grads, base_grads):
        assert torch.equal(got, want)
    unused = torch.ones(E, dtype = torch.bool, device = DEVICE)
    unused[pool] = False
    for g in grads[2:]:
        assert g[unused].abs().sum().item() == 0

    stats = mu.SELECTIVE_DEQUANT_STATS
    assert stats["plans"] == 1
    # gate_up + down, each read in forward and again in backward.
    per_read = 6 if mode != "chunked" else E
    assert stats["experts_dequantized"] == 4 * per_read
    assert stats["experts_total"] == stats["dequant_calls"] * E
    if mode == "selective":
        assert stats["dequant_calls"] == 4
    else:
        assert stats["dequant_calls"] == 4 * -(-per_read // 4)


def test_nearly_all_experts_routed_keeps_the_full_stack_path(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_SELECTIVE_DEQUANT", "1")
    experts = _Experts(False)
    sources = (experts.gate_up_proj, experts.down_proj)
    counts = torch.ones(E, dtype = torch.int32, device = DEVICE)
    assert mu._selective_dequant_plan(sources, counts, E) is None
    counts[3] = 0   # 15 of 16 routed: above 7/8
    assert mu._selective_dequant_plan(sources, counts, E - 1) is None
    counts[4] = 0
    plan = mu._selective_dequant_plan(sources, counts, E - 2)
    assert plan is not None and plan.chunks[0][0].numel() == E - 2
    monkeypatch.setenv("UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", "8")
    plan = mu._selective_dequant_plan(sources, torch.ones(E, dtype = torch.int32, device = DEVICE), E)
    assert [c[0] for c in plan.chunks] == [slice(0, 8), slice(8, 16)]


def test_plan_declines_unsplittable_or_plain_weights(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_SELECTIVE_DEQUANT", "1")
    counts = torch.tensor([2] + [0] * (E - 1), dtype = torch.int32, device = DEVICE)
    plain = torch.zeros(E, 2 * I, H, dtype = torch.bfloat16, device = DEVICE)
    assert mu._selective_dequant_plan((plain,), counts, 2) is None
    odd = _quantized((E, 3, 7), False)   # 21 weights per expert: blocks straddle experts
    assert mu._selective_dequant_plan((odd,), counts, 2) is None


def test_chunked_without_selective_skips_empty_chunks(monkeypatch):
    torch.manual_seed(0)
    experts = _Experts(False)
    T = 16
    hidden = torch.randn(T, H, dtype = torch.bfloat16, device = DEVICE)
    pool = torch.tensor([0, 2, 5, 7], device = DEVICE)
    top_k_index = pool[torch.stack([torch.randperm(4, device = DEVICE)[:TOP_K] for _ in range(T)])]
    top_k_weights = torch.rand(T, TOP_K, dtype = torch.bfloat16, device = DEVICE)
    lora = {
        "gate_up_proj": (torch.randn(E, H, RANK, device = DEVICE) * 0.1, torch.randn(E, RANK, 2 * I, device = DEVICE) * 0.1),
        "down_proj": (torch.randn(E, I, RANK, device = DEVICE) * 0.1, torch.randn(E, RANK, H, device = DEVICE) * 0.1),
    }
    base_out, base_grads = _run(experts, hidden, top_k_index, top_k_weights, lora, monkeypatch)
    monkeypatch.setenv("UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", "4")
    out, grads = _run(experts, hidden, top_k_index, top_k_weights, lora, monkeypatch)
    assert torch.equal(out, base_out)
    for got, want in zip(grads, base_grads):
        assert torch.equal(got, want)
    stats = mu.SELECTIVE_DEQUANT_STATS
    assert stats["dequant_calls"] == 4 * 2
    assert stats["experts_dequantized"] == 4 * 8

    sources = (experts.gate_up_proj, experts.down_proj)
    assert mu._selective_dequant_plan(sources, torch.zeros(E, dtype = torch.int32, device = DEVICE), 0) is None


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("T", [1, 3, 5])
def test_default_capped_plan_is_sync_free_and_bit_exact(nested, T, monkeypatch):
    torch.manual_seed(T)
    experts = _Experts(nested)
    hidden = torch.randn(T, H, dtype = torch.bfloat16, device = DEVICE)
    pool = torch.tensor([2, 7, 11, 12, 15], device = DEVICE)
    top_k_index = pool[torch.stack([torch.randperm(5, device = DEVICE)[:TOP_K] for _ in range(T)])]
    top_k_weights = torch.rand(T, TOP_K, dtype = torch.bfloat16, device = DEVICE)
    lora = {
        "gate_up_proj": (torch.randn(E, H, RANK, device = DEVICE) * 0.1, torch.randn(E, RANK, 2 * I, device = DEVICE) * 0.1),
        "down_proj": (torch.randn(E, I, RANK, device = DEVICE) * 0.1, torch.randn(E, RANK, H, device = DEVICE) * 0.1),
    }
    monkeypatch.setenv("UNSLOTH_MOE_SELECTIVE_DEQUANT", "0")
    base_out, base_grads = _run(experts, hidden, top_k_index, top_k_weights, lora, monkeypatch)
    assert mu.SELECTIVE_DEQUANT_STATS["dequant_calls"] == 0
    monkeypatch.delenv("UNSLOTH_MOE_SELECTIVE_DEQUANT")

    host_reads = []
    item, tolist = torch.Tensor.item, torch.Tensor.tolist
    monkeypatch.setattr(torch.Tensor, "item", lambda self: host_reads.append("item") or item(self))
    monkeypatch.setattr(torch.Tensor, "tolist", lambda self: host_reads.append("tolist") or tolist(self))
    out, grads = _run(experts, hidden, top_k_index, top_k_weights, lora, monkeypatch)
    monkeypatch.setattr(torch.Tensor, "item", item)
    monkeypatch.setattr(torch.Tensor, "tolist", tolist)

    # Without a grouped kernel the experts run one by one, and the loop reads where each expert's rows end.
    assert host_reads == ([] if DEVICE == "cuda" and not torch.version.hip else ["tolist"] * 2)
    assert torch.equal(out, base_out)
    for got, want in zip(grads, base_grads):
        assert torch.equal(got, want)
    stats = mu.SELECTIVE_DEQUANT_STATS
    assert stats["plans"] == 1
    assert stats["dequant_calls"] == 4
    assert stats["experts_dequantized"] == 4 * T * TOP_K


def test_default_capped_plan_declines_when_rows_cover_the_stack(monkeypatch):
    experts = _Experts(False)
    sources = (experts.gate_up_proj, experts.down_proj)
    counts = torch.zeros(E, dtype = torch.int32, device = DEVICE)
    counts[:2] = 7
    assert mu._selective_dequant_plan(sources, counts, 14) is not None
    counts[2] = 1
    assert mu._selective_dequant_plan(sources, counts, 15) is None
    assert mu._selective_dequant_plan(sources, torch.zeros(E, dtype = torch.int32, device = DEVICE), 0) is None
    monkeypatch.setenv("UNSLOTH_MOE_SELECTIVE_DEQUANT", "0")
    assert mu._selective_dequant_plan(sources, counts, 2) is None
    plain = torch.zeros(E, 2 * I, H, dtype = torch.bfloat16, device = DEVICE)
    monkeypatch.delenv("UNSLOTH_MOE_SELECTIVE_DEQUANT")
    assert mu._selective_dequant_plan((plain,), counts, 2) is None
    counts = torch.zeros(E, dtype = torch.int32, device = DEVICE)
    counts[5], counts[9] = 2, 1
    ids, row_lo, row_hi, offsets = mu._selective_dequant_plan(sources, counts, 3).chunks[0]
    assert (row_lo, row_hi) == (0, 3) and ids.tolist() == [5, 9, 0] and offsets.tolist() == [2, 3, 3]


def _routed_all(T, monkeypatch):
    torch.manual_seed(1)
    hidden = torch.randn(T, H, dtype = torch.bfloat16, device = DEVICE)
    top_k_index = torch.stack([torch.randperm(E, device = DEVICE)[:TOP_K] for _ in range(T)])
    top_k_weights = torch.rand(T, TOP_K, dtype = torch.bfloat16, device = DEVICE)
    lora = {
        "gate_up_proj": (torch.randn(E, H, RANK, device = DEVICE) * 0.1, torch.randn(E, RANK, 2 * I, device = DEVICE) * 0.1),
        "down_proj": (torch.randn(E, I, RANK, device = DEVICE) * 0.1, torch.randn(E, RANK, H, device = DEVICE) * 0.1),
    }
    return hidden, top_k_index, top_k_weights, lora


def test_scratch_cap_chunks_the_whole_stack_bit_exactly(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_DEQUANT_MAX_MB", raising = False)
    experts = _Experts(True)
    hidden, top_k_index, top_k_weights, lora = _routed_all(64, monkeypatch)
    base_out, base_grads = _run(experts, hidden, top_k_index, top_k_weights, lora, monkeypatch)
    assert mu.SELECTIVE_DEQUANT_STATS["dequant_calls"] == 0
    per_expert = 2 * I * H * 2   # gate_up, bf16: the larger stack
    monkeypatch.setenv("UNSLOTH_MOE_DEQUANT_MAX_MB", str(5 * per_expert / 2**20))
    out, grads = _run(experts, hidden, top_k_index, top_k_weights, lora, monkeypatch)
    assert torch.equal(out, base_out)
    for got, want in zip(grads, base_grads):
        assert torch.equal(got, want)
    stats = mu.SELECTIVE_DEQUANT_STATS
    assert stats["plans"] == 1
    assert stats["dequant_calls"] == 4 * -(-E // 5)
    for key in stats:
        stats[key] = 0
    monkeypatch.setenv("UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", "0")
    _run(experts, hidden, top_k_index, top_k_weights, lora, monkeypatch)
    assert stats["dequant_calls"] == 0


def _headroom(monkeypatch, gib, calls = None):
    def fake(index):
        if calls is not None:
            calls.append(index)
        free = int(gib * 2**30)
        return free, lambda: free
    monkeypatch.setattr(mu, "_device_headroom_bytes", fake, raising = False)


class _Flagged:
    _unsloth_dequant_scratch_fraction = 0.025


MINI = [(128, (2304, 2304)), (128, (2304, 1152))]


def test_scratch_fraction_follows_the_experts_class_and_the_card(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_DEQUANT_MAX_MB", raising = False)
    cuda0 = torch.device("cuda", 0)
    monkeypatch.setitem(mu._DEVICE_TOTAL_BYTES, 0, int(14.56 * 2**30))
    _headroom(monkeypatch, 1.0)
    cap = 0.025 * 14.56 * 2**30
    assert mu._auto_dequant_chunk_experts(MINI, torch.float16, object(), cuda0) == 0
    assert mu._auto_dequant_chunk_experts(MINI, torch.float16, _Flagged(), torch.device("cpu")) == 0
    chunk = mu._auto_dequant_chunk_experts(MINI, torch.float16, _Flagged(), cuda0)
    assert chunk == int(cap // (2304 * 2304 * 2)) == 36
    # Stacks up to twice the cap stay whole with no free-memory read.
    calls = []
    _headroom(monkeypatch, 0.0, calls)
    assert mu._auto_dequant_chunk_experts(MINI[1:], torch.float16, _Flagged(), cuda0) == 0
    monkeypatch.setitem(mu._DEVICE_TOTAL_BYTES, 0, int(39.4 * 2**30))
    assert mu._auto_dequant_chunk_experts(MINI, torch.float16, _Flagged(), cuda0) == 0
    assert calls == []
    small = [(384, (4608, 4608)), (384, (4608, 2304))]
    monkeypatch.setitem(mu._DEVICE_TOTAL_BYTES, 0, int(79.2 * 2**30))
    _headroom(monkeypatch, 20.0)
    assert mu._auto_dequant_chunk_experts(small, torch.float16, _Flagged(), cuda0) == int(0.025 * 79.2 * 2**30 // (4608 * 4608 * 2))


def _checkpoint_frame():
    from unsloth_zoo.gradient_checkpointing import CheckpointRoutingFrame
    return CheckpointRoutingFrame()


def test_auto_chunking_waits_for_memory_need(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_DEQUANT_MAX_MB", raising = False)
    for index in (0, 1):
        monkeypatch.setitem(mu._DEVICE_TOTAL_BYTES, index, int(21.96 * 2**30))
    cuda0, cuda1 = torch.device("cuda", 0), torch.device("cuda", 1)
    _headroom(monkeypatch, 8.0)
    assert mu._auto_dequant_chunk_experts(MINI, torch.float16, _Flagged(), cuda0) == 0
    # Twice the scratch plus one cap of slack (2.54 + 0.55 GiB) is the bar.
    _headroom(monkeypatch, 3.2)
    assert mu._auto_dequant_chunk_experts(MINI, torch.float16, _Flagged(), cuda0) == 0
    _headroom(monkeypatch, 2.5)
    frame, layer = _checkpoint_frame(), _Flagged()
    chunk = mu._auto_dequant_chunk_experts(MINI, torch.float16, layer, cuda0, checkpoint_call = (frame, 0, False))
    assert chunk == int(0.025 * 21.96 * 2**30 // (2304 * 2304 * 2)) == 55
    calls = []
    _headroom(monkeypatch, 8.0, calls)
    frame.replaying = True
    assert mu._auto_dequant_chunk_experts(MINI, torch.float16, layer, cuda0, checkpoint_call = (frame, 0, True)) == 55
    assert calls == []
    assert mu._auto_dequant_chunk_experts(MINI, torch.float16, _Flagged(), cuda1) == 0
    # The unchunked plan's real scratch decides, not the whole stack's.
    _headroom(monkeypatch, 0.5)
    assert mu._auto_dequant_chunk_experts(MINI, torch.float16, _Flagged(), cuda0, experts_needed = 16) == 0


def test_a_transient_shortfall_clears_once_memory_is_back(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_DEQUANT_MAX_MB", raising = False)
    monkeypatch.setitem(mu._DEVICE_TOTAL_BYTES, 0, int(21.96 * 2**30))
    cuda0 = torch.device("cuda", 0)
    _headroom(monkeypatch, 2.5)
    assert mu._auto_dequant_chunk_experts(MINI, torch.float16, _Flagged(), cuda0) == 55
    calls = []
    _headroom(monkeypatch, 8.0, calls)
    assert mu._auto_dequant_chunk_experts(MINI, torch.float16, _Flagged(), cuda0) == 0
    assert calls == [0]
    frame = _checkpoint_frame()
    frame.replaying = True
    _headroom(monkeypatch, 2.5)
    assert mu._auto_dequant_chunk_experts(MINI, torch.float16, _Flagged(), cuda0, checkpoint_call = (frame, 0, True)) == 55
    assert frame.dequant_chunks == {}


def test_replay_keeps_its_own_layers_first_pass_decision(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_DEQUANT_MAX_MB", raising = False)
    monkeypatch.setitem(mu._DEVICE_TOTAL_BYTES, 0, int(21.96 * 2**30))
    cuda0 = torch.device("cuda", 0)
    frame_a, frame_b, layer_a, layer_b = _checkpoint_frame(), _checkpoint_frame(), _Flagged(), _Flagged()
    decide = lambda layer, frame, replaying: mu._auto_dequant_chunk_experts(
        MINI, torch.float16, layer, cuda0, checkpoint_call = (frame, 0, replaying),
    )
    _headroom(monkeypatch, 8.0)
    assert decide(layer_a, frame_a, False) == 0
    _headroom(monkeypatch, 2.5)
    assert decide(layer_b, frame_b, False) == 55
    for free_b, free_a in ((2.5, 8.0), (8.0, 2.5), (8.0, 8.0)):
        calls = []
        _headroom(monkeypatch, free_b, calls)
        assert decide(layer_b, frame_b, True) == 55
        _headroom(monkeypatch, free_a, calls)
        assert decide(layer_a, frame_a, True) == 0
        assert calls == []
    _headroom(monkeypatch, 8.0)
    assert mu._auto_dequant_chunk_experts(MINI, torch.float16, layer_a, cuda0) == 0
    _headroom(monkeypatch, 2.5)
    assert mu._auto_dequant_chunk_experts(MINI, torch.float16, layer_a, cuda0) == 55


def test_capture_check_asks_the_counts_device(monkeypatch):
    import contextlib

    experts = _Experts(True)
    sources = (experts.gate_up_proj, experts.down_proj)
    monkeypatch.setenv("UNSLOTH_MOE_DEQUANT_MAX_MB", str(5 * 2 * I * H * 2 / 2**20))   # a cap: no driver reading
    current = {"index": 0}

    @contextlib.contextmanager
    def device(d):
        before, current["index"] = current["index"], torch.device(d).index
        try:
            yield
        finally:
            current["index"] = before

    monkeypatch.setattr(torch.cuda, "device", device)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: current["index"] == 1)

    class _Counts:
        device = torch.device("cuda", 1)

        def numel(self):
            return E

        def tolist(self):
            raise AssertionError("counts read on the host during capture")

    for chunk_env in (None, "4"):
        if chunk_env is None:
            monkeypatch.delenv("UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", raising = False)
        else:
            monkeypatch.setenv("UNSLOTH_MOE_DEQUANT_CHUNK_EXPERTS", chunk_env)
        assert mu._selective_dequant_plan(sources, _Counts(), E, experts_module = experts) is None
    assert current["index"] == 0


def test_unflagged_models_skip_the_scratch_cap_prep(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_DEQUANT_MAX_MB", raising = False)
    experts = _Experts(False)
    sources = (experts.gate_up_proj, experts.down_proj)
    calls = []
    real = mu._bnb4bit_expert_split
    monkeypatch.setattr(mu, "_bnb4bit_expert_split", lambda param: calls.append(1) or real(param))
    counts = torch.ones(E, dtype = torch.int32, device = DEVICE)
    assert mu._selective_dequant_plan(sources, counts, E, experts_module = experts) is None
    assert calls == []


def test_scratch_cap_keeps_a_sparse_plan_that_already_fits(monkeypatch):
    experts = _Experts(True)
    sources = (experts.gate_up_proj, experts.down_proj)
    per_expert = 2 * I * H * 2
    monkeypatch.setenv("UNSLOTH_MOE_DEQUANT_MAX_MB", str(5 * per_expert / 2**20))
    counts = torch.zeros(E, dtype = torch.int32, device = DEVICE)
    counts[1], counts[9] = 1, 1
    plan = mu._selective_dequant_plan(sources, counts, 2, experts_module = experts)
    assert plan is not None and len(plan.chunks) == 1
    ids, row_lo, row_hi, _ = plan.chunks[0]
    assert isinstance(ids, torch.Tensor) and ids.tolist() == [1, 9] and (row_lo, row_hi) == (0, 2)
    counts = torch.ones(E, dtype = torch.int32, device = DEVICE)
    plan = mu._selective_dequant_plan(sources, counts, E, experts_module = experts)
    assert [c[0] for c in plan.chunks] == [slice(0, 5), slice(5, 10), slice(10, 15), slice(15, 16)]


def test_scratch_cap_chunks_only_the_routed_experts(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MOE_DEQUANT_MAX_MB", raising = False)
    torch.manual_seed(0)
    experts = _Experts(True)
    T = 24   # 48 rows: the sync-free plan declines, the whole stack would be read
    hidden = torch.randn(T, H, dtype = torch.bfloat16, device = DEVICE)
    pool = torch.tensor([0, 3, 4, 9, 10, 14], device = DEVICE)
    top_k_index = pool[torch.stack([torch.randperm(6, device = DEVICE)[:TOP_K] for _ in range(T)])]
    top_k_weights = torch.rand(T, TOP_K, dtype = torch.bfloat16, device = DEVICE)
    lora = {
        "gate_up_proj": (torch.randn(E, H, RANK, device = DEVICE) * 0.1, torch.randn(E, RANK, 2 * I, device = DEVICE) * 0.1),
        "down_proj": (torch.randn(E, I, RANK, device = DEVICE) * 0.1, torch.randn(E, RANK, H, device = DEVICE) * 0.1),
    }
    base_out, base_grads = _run(experts, hidden, top_k_index, top_k_weights, lora, monkeypatch)
    monkeypatch.setenv("UNSLOTH_MOE_DEQUANT_MAX_MB", str(4 * 2 * I * H * 2 / 2**20))
    for key in mu.SELECTIVE_DEQUANT_STATS:
        mu.SELECTIVE_DEQUANT_STATS[key] = 0
    out, grads = _run(experts, hidden, top_k_index, top_k_weights, lora, monkeypatch)
    assert torch.equal(out, base_out)
    for got, want in zip(grads, base_grads):
        assert torch.equal(got, want)
    stats = mu.SELECTIVE_DEQUANT_STATS
    assert stats["experts_dequantized"] == 4 * 6
    assert stats["dequant_calls"] == 4 * 2


def test_fused_gate_up_still_plans_the_down_stack(monkeypatch):
    torch.manual_seed(5)
    experts = _Experts(False)
    T = 3
    hidden = torch.randn(T, H, dtype = torch.bfloat16, device = DEVICE)
    pool = torch.tensor([2, 7, 11, 12, 15], device = DEVICE)
    top_k_index = pool[torch.stack([torch.randperm(5, device = DEVICE)[:TOP_K] for _ in range(T)])]
    top_k_weights = torch.rand(T, TOP_K, dtype = torch.bfloat16, device = DEVICE)
    real = mu._nf4_fused_base_mm

    def fused_gate_up(inputs, offsets, source, proj_type, *args):
        if proj_type != "gate_up":
            return None
        w = mu.preprocess_weight(mu._get_base_weight(source, inputs.dtype), "gate_up", H, None, experts_module = experts)
        return mu._grouped_mm_with_backward_fix(inputs, w, offsets)

    monkeypatch.setattr(mu, "_nf4_fused_base_mm", fused_gate_up)
    out, _ = _run(experts, hidden, top_k_index, top_k_weights, {}, monkeypatch)
    stats = mu.SELECTIVE_DEQUANT_STATS
    assert stats["plans"] == 1
    # down only (gate_up fused), forward + backward, routed experts only
    assert stats["experts_dequantized"] == 2 * T * TOP_K and stats["experts_total"] == 2 * E
    monkeypatch.setattr(mu, "_nf4_fused_base_mm", real)
