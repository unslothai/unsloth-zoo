# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Experts multiplied one after the other: the bf16 product starts from the LoRA term, so a small LoRA is not rounded away."""

import inspect
import os
from types import SimpleNamespace

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import pytest
import torch
import torch.nn as nn

import unsloth_zoo.gradient_checkpointing as GC
from unsloth_zoo.temporary_patches import moe_gc_keep_base as KB
from unsloth_zoo.temporary_patches import moe_utils as MU

BF16 = torch.bfloat16
E, H, I, T, TOP_K, R = 6, 64, 48, 96, 2, 8


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    for name in ("UNSLOTH_LORA_FIRST_PEFT", "UNSLOTH_MOE_RECOMPUTE", "UNSLOTH_MOE_LORA_FOLD", "UNSLOTH_MOE_GC_KEEP_BASE"):
        monkeypatch.delenv(name, raising = False)
    monkeypatch.setenv("UNSLOTH_MOE_GC_KEEP_BASE_MB", "64")
    monkeypatch.setattr(MU, "_TORCH_GROUPED_MM_SUPPORTED", True)   # a CPU stands in for a Radeon card
    monkeypatch.setenv("UNSLOTH_MOE_BACKEND", "grouped_mm")
    MU.select_moe_backend.cache_clear()
    KB.KEEP_BASE_STATS.clear()
    yield
    MU.select_moe_backend.cache_clear()


def _rand(*shape, seed = 0, scale = 1.0, dtype = BF16):
    return (torch.randn(*shape, generator = torch.Generator().manual_seed(seed)) * scale).to(dtype)


class _Experts(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_experts = E
        self.gate_up_proj = nn.Parameter(_rand(E, 2 * I, H, seed = 1, scale = H ** -0.5), requires_grad = False)
        self.down_proj = nn.Parameter(_rand(E, H, I, seed = 2, scale = I ** -0.5), requires_grad = False)
        self.act_fn = nn.SiLU()


def _lora(size):
    """A LoRA whose output is about `size` of the base output, in the layout that the wrappers stash."""
    a = lambda n, seed: _rand(E, n, R, seed = seed, scale = n ** -0.5, dtype = torch.float32)
    b = lambda n, seed: _rand(E, R, n, seed = seed, scale = R ** -0.5 * size, dtype = torch.float32)
    return [t.requires_grad_(True) for t in (a(H, 3), b(2 * I, 4), a(I, 5), b(H, 6))]


def _run(forward, experts, lora, x, dtype = BF16):
    index = torch.stack([torch.randperm(E, generator = torch.Generator().manual_seed(i))[:TOP_K] for i in range(T)])
    weights = torch.full((T, TOP_K), 1 / TOP_K, dtype = dtype)
    setattr(experts, MU.moe_lora_stash_name("gate_up_proj"), (lora[0], lora[1], 2.0))
    setattr(experts, MU.moe_lora_stash_name("down_proj"), (lora[2], lora[3], 2.0))
    return forward(experts, x, index, weights)


def _share(forward, experts, size = 2e-4):
    """How much of the change that the LoRA makes in float32 is in the bf16 output."""
    x, zero, small = _rand(T, H, seed = 7), _lora(0.0), _lora(size)
    exact = _Experts().float()
    got, want = [], []
    with torch.no_grad():
        for sign in (1, -1):
            lora = [t * sign if i % 2 else t for i, t in enumerate(small)]
            got.append(_run(forward, experts, lora, x).double())
            want.append(_run(MU.forward_native_moe_loop, exact, lora, x.float(), torch.float32).double())
    change = want[0] - want[1]
    return float(((got[0] - got[1]) * change).sum() / change.square().sum())


BACKENDS = {"grouped": MU.forward_native_grouped_mm, "loop": MU.forward_native_moe_loop}


@pytest.mark.parametrize("backend", list(BACKENDS))
def test_a_small_lora_reaches_the_output(monkeypatch, backend):
    assert _share(BACKENDS[backend], _Experts()) == pytest.approx(1.0, abs = 0.1)
    monkeypatch.setenv("UNSLOTH_LORA_FIRST_PEFT", "0")
    assert _share(BACKENDS[backend], _Experts()) < 0.5


def test_compiled_as_eager():
    experts = _Experts()
    compiled = torch.compile(MU.forward_native_grouped_mm, backend = "aot_eager")
    outs, grads = [], []
    for forward in (MU.forward_native_grouped_mm, compiled):
        x, lora = _rand(T, H, seed = 7).requires_grad_(True), _lora(2e-2)
        out = _run(forward, experts, lora, x)
        out.float().square().mean().backward()
        outs.append(out.detach())
        grads.append([x.grad] + [t.grad for t in lora])
    assert torch.equal(*outs)
    # bf16 rounding on torch 2.9: up to 5e-3 apart, each side 5e-3 to 9e-3 from float64.
    for a, b in zip(*grads):
        assert (a.float() - b.float()).norm() <= 1e-2 * a.float().norm()


@pytest.mark.parametrize("backend", list(BACKENDS))
@pytest.mark.parametrize("recompute", ["0", "1"])
def test_gradients_match_float32(monkeypatch, backend, recompute):
    monkeypatch.setenv("UNSLOTH_MOE_RECOMPUTE", recompute)
    grads = []
    for dtype in (BF16, torch.float32):
        experts = _Experts().to(dtype)
        x, lora = _rand(T, H, seed = 7).to(dtype).requires_grad_(True), _lora(2e-2)
        _run(BACKENDS[backend], experts, lora, x, dtype).float().square().mean().backward()
        grads.append([x.grad] + [t.grad for t in lora])
    for a, b in zip(*grads):
        assert (a.float() - b.float()).norm() <= 2e-2 * b.float().norm()


def test_the_checkpoint_replay_reuses_the_output_with_the_lora_in_it():
    offsets = torch.tensor([20, 20, 50, 70, 90, T], dtype = torch.int32)
    weight = _rand(E, 2 * I, H, seed = 1, scale = H ** -0.5).requires_grad_(False)
    provider = lambda experts = None: weight.transpose(-2, -1)
    frame, module, results = GC.CheckpointRoutingFrame(), nn.Identity(), []
    kept = [KB.KeepSlot(frame, 0, replaying, module) for replaying in (False, True)]
    for slots in ([None], kept):
        x, lora = _rand(T, H, seed = 7).requires_grad_(True), _lora(2e-4)
        for slot in slots:
            with torch.set_grad_enabled(slot is None or slot.replaying):
                out, left = MU._moe_base_and_lora(
                    x, offsets, provider, True, None, (lora[0], lora[1], 2.0), weight, slot, "gate_up",
                )
            assert left is None
        out.float().square().mean().backward()
        results.append([out.detach(), x.grad, lora[0].grad, lora[1].grad])
    assert KB.KEEP_BASE_STATS["reused"] == 1
    assert all(torch.equal(a, b) for a, b in zip(*results))


def test_chunks_of_experts_give_the_same_product():
    offsets = torch.tensor([20, 20, 50, 70, 90, T], dtype = torch.int32)
    weight = _rand(E, H, 2 * I, seed = 1, scale = H ** -0.5)
    x, addend = _rand(T, H, seed = 7), _rand(T, 2 * I, seed = 8, scale = 1e-3)
    chunks = [(torch.tensor([0, 1, 2]), 0, 50, torch.tensor([20, 20, 50])),
              (torch.tensor([3, 4, 5]), 50, T, torch.tensor([20, 40, T - 50]))]
    given = addend.clone()
    whole = MU._grouped_addmm_plan(x, offsets, lambda: weight, None, given)
    assert whole is given   # no second output beside the weight
    parts = MU._grouped_addmm_plan(x, offsets, lambda experts: weight[experts], SimpleNamespace(chunks = chunks), addend)
    assert torch.equal(whole, parts)


def test_a_trained_base_keeps_its_own_gradient():
    weight = _rand(E, 2 * I, H, seed = 1).requires_grad_(True)
    assert not MU._lora_starts_base_mm(_rand(T, H), weight)
    assert MU._lora_starts_base_mm(_rand(T, H), weight.detach())
    assert not MU._lora_starts_base_mm(_rand(T, H, dtype = torch.float32), weight.detach())


def test_16bit_experts_on_the_cpu():
    """Through FastCPUModel: the same LoRA in bf16 and in float32."""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from unsloth_zoo.cpu import bnb_experts as B
    from unsloth_zoo.cpu.loader import FastCPUModel
    config = transformers.Qwen3MoeConfig(
        vocab_size = 64, hidden_size = H, intermediate_size = 64, moe_intermediate_size = I, num_hidden_layers = 1,
        num_attention_heads = 4, num_key_value_heads = 4, head_dim = 16, num_experts = E, num_experts_per_tok = TOP_K,
    )
    outs, grads = [], []
    for dtype in (BF16, torch.float32):
        torch.manual_seed(0)
        model = transformers.AutoModelForCausalLM.from_config(config, dtype = torch.float32).to(dtype)
        experts = model.model.layers[0].mlp.experts
        if not isinstance(getattr(experts, "gate_up_proj", None), nn.Parameter):
            pytest.skip("this transformers keeps one Linear per expert")
        model = FastCPUModel.get_peft_model(
            model, r = 4, lora_alpha = 4, use_gradient_checkpointing = False, target_modules = ["gate_up_proj", "down_proj"],
        )
        forward = type(experts).forward
        assert (forward is B._forward_16bit) == (dtype == BF16)
        # Unsloth's expert parallel refuses a forward with other arguments.
        assert list(inspect.signature(forward).parameters) == ["self", "hidden_states", "top_k_index", "top_k_weights"]
        layer = model.base_model.model.model.layers[0].mlp.experts
        x = _rand(T, H, seed = 7).to(dtype).requires_grad_(True)
        index = torch.arange(T)[:, None].add(torch.arange(TOP_K)) % E
        got = []
        for sign in (1, -1):
            for i, (name, p) in enumerate((n, p) for n, p in model.named_parameters() if "lora_" in n):
                p.data = _rand(*p.shape, seed = i, scale = 5e-4 * sign if "lora_B" in name else 0.1, dtype = p.dtype)
            got.append(layer(x, index, torch.full((T, TOP_K), 0.5, dtype = dtype)))
        got[1].float().square().mean().backward()
        outs.append((got[0].double() - got[1].double()).detach())
        grads.append([x.grad] + [p.grad for name, p in model.named_parameters() if p.grad is not None])
    assert float((outs[0] * outs[1]).sum() / outs[1].square().sum()) == pytest.approx(1.0, abs = 0.15)
    assert len(grads[0]) == len(grads[1]) == 5
    for a, b in zip(*grads):
        assert (a.float() - b.float()).norm() <= 3e-2 * b.float().norm()


def test_4bit_experts_on_the_cpu():
    from unsloth_zoo.cpu import bnb_experts as B
    weight = _rand(E, 2 * I, H, seed = 1, scale = H ** -0.5)
    weight._original_shape = weight.shape
    counts = [20, 0, 30, 20, 20, 6]
    x, lora = _rand(T, H, seed = 7), _lora(2e-4)
    real, B.decode_expert = B.decode_expert, lambda w, expert, dtype = None: w[expert]
    try:
        got = [B.expert_linear(x, weight, counts, [(s * lora[1].transpose(1, 2), lora[0].transpose(1, 2), 2.0)]).double()
               for s in (1, -1)]
    finally:
        B.decode_expert = real
    expert = torch.repeat_interleave(torch.arange(E), torch.tensor(counts))
    change = 4 * torch.einsum("mk,mkr,mrn->mn", x.double(), lora[0][expert].double(), lora[1][expert].double())
    assert float(((got[0] - got[1]) * change).sum() / change.square().sum()) == pytest.approx(1.0, abs = 0.1)


@pytest.mark.parametrize("first", ["1", "0"])
@pytest.mark.parametrize("with_lora", [False, True])
def test_experts_on_the_cpu_pass_the_gradient_on(monkeypatch, first, with_lora):
    """Also without a LoRA of their own: LoRA on the attention only, or an adapter that is switched off."""
    from unsloth_zoo.cpu import bnb_experts as B
    monkeypatch.setenv("UNSLOTH_LORA_FIRST_PEFT", first)
    weight, counts, lora = _rand(E, 2 * I, H, seed = 1, scale = H ** -0.5), [20, 0, 30, 20, 20, 6], _lora(2e-2)
    factors = [(lora[1].transpose(1, 2), lora[0].transpose(1, 2), 2.0)] if with_lora else ()
    x, grad = _rand(T, H, seed = 7).requires_grad_(True), _rand(T, 2 * I, seed = 8)
    B.expert_linear(x, weight, counts, factors).backward(grad)
    expert = torch.repeat_interleave(torch.arange(E), torch.tensor(counts))
    dense = weight.double() + (2 * (lora[0] @ lora[1]).transpose(1, 2).double() if with_lora else 0)
    want = torch.einsum("mn,mnk->mk", grad.double(), dense[expert].detach())
    assert (x.grad.double() - want).norm() <= 1e-2 * want.norm()
