# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""vLLM's own LoRA: an update under half a step of a layer's output still reaches it on average."""

import os
import types

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import pytest
import torch

from unsloth_zoo import vllm_lora_add as A

VU = pytest.importorskip("unsloth_zoo.vllm_utils")
BF16 = torch.bfloat16


def _case(M = 512, N = 384, size = 2e-3, device = "cpu"):
    g = torch.Generator().manual_seed(0)
    out = torch.randn(M, N, generator = g).to(BF16)
    term = (torch.randn(M, N, generator = g) * size).to(BF16)
    mapping = torch.zeros(M, dtype = torch.int64)
    mapping[::7] = -1
    return out.to(device), term.to(device), mapping.to(device)


def _fill(term):
    return lambda t: t.copy_(term)


@pytest.mark.parametrize("size", [1e-4, 2e-3, 3e-1])
def test_a_small_update_arrives_on_average(size):
    out, term, mapping = _case(size = size)
    new = out.clone()
    assert A.add_by_chance(new, _fill(term), mapping)
    served = mapping >= 0
    assert torch.equal(new[~served], out[~served])
    moved, want = (new.float() - out.float())[served].double(), term.float()[served].double()
    # The noise of one rounding step per value, averaged over all of them.
    noise = ((new.float() - out.float() - term.float())[served].double() * want).square().sum().sqrt()
    assert ((moved * want).sum() - want.square().sum()).abs() < 5 * noise
    exact = out.float() + term.float()
    step = torch.maximum(out.float().abs(), exact.abs()) * 2.0 ** -7
    assert ((new.float() - exact).abs()[served] <= step[served]).all()
    plain = ((out + term).float() - out.float())[served].double()
    if size == 1e-4: assert (plain * want).sum() < 0.1 * want.square().sum()  # vLLM's own order


def test_values_that_need_no_rounding_stay():
    out = torch.tensor([[1.0, -2.0, 0.0, float("inf")]], dtype = BF16)
    term = torch.tensor([[0.0, 1.0, 0.5, 1.0]], dtype = BF16)
    assert A.add_by_chance(out, _fill(term), torch.zeros(1, dtype = torch.int64))
    assert out.tolist() == [[1.0, -1.0, 0.5, float("inf")]]


def test_the_draw_does_not_depend_on_the_batch():
    out, term, mapping = _case()
    mapping[:] = 0
    whole, part = out.clone(), out[100:110].clone()
    A.add_by_chance(whole, _fill(term), mapping)
    A.add_by_chance(part, _fill(term[100:110]), mapping[100:110])
    assert torch.equal(whole[100:110], part)


def test_other_dtypes_are_left_to_vllm():
    out = torch.zeros(2, 4)
    assert not A.add_by_chance(out, None, torch.zeros(2, dtype = torch.int64))
    assert not A.add_by_chance(out.half(), None, torch.zeros(2, dtype = torch.int64))


@pytest.mark.skipif(not torch.cuda.is_available() or A.triton is None, reason = "needs a GPU")
@pytest.mark.parametrize("M, N", [(1, 256), (5, 1000), (64, 4096), (2048, 2560)])
def test_the_kernel_equals_the_reference(M, N):
    out, term, mapping = _case(M, N, device = "cuda")
    # A slice of a wider output, as the fused query, key and value layer has.
    wide = torch.zeros(M, N + 24, dtype = BF16, device = "cuda")
    wide[:, 8:8 + N] = out
    assert A.add_by_chance(wide[:, 8:8 + N], _fill(term), mapping)
    assert not A._FAILED
    assert torch.equal(wide[:, 8:8 + N], A._add_reference(out, term, mapping >= 0))
    assert not wide[:, :8].any() and not wide[:, 8 + N:].any()


def test_switch(monkeypatch):
    monkeypatch.delenv("UNSLOTH_MERGE_ROUNDING", raising = False)
    assert VU._vllm_lora_add_by_chance()
    monkeypatch.setenv("UNSLOTH_MERGE_ROUNDING", "nearest")
    assert not VU._vllm_lora_add_by_chance()


@pytest.mark.parametrize("dtype, experts, fused, dual, keeps", [
    (BF16, False, True, False, True),
    (BF16, True, True, False, False),   # fused experts have a LoRA kernel of their own
    (BF16, True, False, False, True),
    (torch.float16, False, False, False, False),
    (BF16, False, False, True, False),  # two streams: vLLM adds the finished term itself
])
def test_when_the_trainer_may_keep_the_whole_lora(monkeypatch, dtype, experts, fused, dual, keeps):
    pytest.importorskip("vllm")
    punica_gpu = pytest.importorskip("vllm.lora.punica_wrapper.punica_gpu")
    from vllm import envs
    monkeypatch.setattr(punica_gpu, "_unsloth_dense_lora", True, raising = False)
    monkeypatch.setattr(envs, "VLLM_LORA_ENABLE_DUAL_STREAM", dual, raising = False)
    layer = type("FusedMoEWithLoRA" if fused else "RowParallelLinearWithLoRA", (), {})()
    monkeypatch.setattr(VU, "_get_vllm_lora_manager", lambda model: types.SimpleNamespace(modules = {"a": layer}))
    runner = types.SimpleNamespace(model_config = types.SimpleNamespace(dtype = dtype))
    monkeypatch.setattr(VU, "_get_vllm_model_runner", lambda model: runner)
    lora = types.SimpleNamespace(lora_A = 1)
    name = "layers.0.mlp.experts.0.up_proj" if experts else "layers.0.self_attn.q_proj"
    model = types.SimpleNamespace(named_modules = lambda: [(name, lora)])
    assert VU._vllm_lora_keeps_updates(model) is keeps
