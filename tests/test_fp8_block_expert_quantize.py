# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import unsloth_zoo.packed_experts as pe

pytestmark = pytest.mark.skipif(not hasattr(torch, "float8_e4m3fn"), reason = "torch without float8_e4m3fn")


def _e4m3_table():
    values, codes = [], []
    for code in range(256):
        sign = -1.0 if code & 0x80 else 1.0
        exp, man = (code >> 3) & 0xF, code & 0x7
        if exp == 0xF and man == 0x7:
            continue
        value = man / 8.0 * 2.0 ** -6 if exp == 0 else (1.0 + man / 8.0) * 2.0 ** (exp - 7)
        values.append(sign * value)
        codes.append(code)
    return torch.tensor(values, dtype = torch.float64), torch.tensor(codes)


def _oracle(rows, block):
    values, codes = _e4m3_table()
    w = rows.to(torch.float64)
    E, N, K = w.shape
    bn, bk = block
    P, Q = -(-N // bn), -(-K // bk)
    scale = torch.ones((E, P, Q), dtype = torch.float64)
    for p in range(P):
        for q in range(Q):
            amax = w[:, p * bn:(p + 1) * bn, q * bk:(q + 1) * bk].abs().amax(dim = (1, 2))
            scale[:, p, q] = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
    full = scale.repeat_interleave(bn, 1)[:, :N].repeat_interleave(bk, 2)[:, :, :K]
    y = (w / full).clamp(-448.0, 448.0)
    dist = (y[..., None] - values).abs()
    best = dist.min(dim = -1, keepdim = True).values
    tied = dist <= best  # a tie goes to the even code (round half to even)
    pick = torch.where(tied, (codes % 2 == 0).double() + 1.0, torch.zeros(())).argmax(dim = -1)
    return codes[pick].to(torch.uint8), scale, values[pick] * full


@pytest.mark.parametrize("shape, block", [((3, 256, 384), (128, 128)), ((2, 200, 136), (128, 128)), ((2, 40, 48), (16, 32))])
def test_fp8_block_rtn_matches_fp64_oracle(shape, block):
    g = torch.Generator().manual_seed(sum(shape))
    rows = torch.randn(shape, generator = g, dtype = torch.float64) * torch.logspace(-3, 1, shape[-1], dtype = torch.float64)
    rows[0, : block[0], : block[1]] = 0.0
    rows = rows.to(torch.bfloat16)
    param = pe.quantize_experts_fp8_block(rows, torch.bfloat16, block = block)
    want_codes, want_scale, want_dense = _oracle(rows, block)
    assert isinstance(param, pe.Fp8BlockExpertParam) and param.packed_format == "fp8_block"
    assert param.dtype == torch.uint8 and tuple(param.shape) == shape and tuple(param.packed_block) == block
    assert param.packed_scales.dtype == torch.float32
    torch.testing.assert_close(param.packed_scales.double(), want_scale, rtol = 2 ** -23, atol = 0)
    # The kernel divides in fp32: a code may differ from the oracle only within fp32 rounding of an e4m3 midpoint.
    values, codes = _e4m3_table()
    lookup = torch.zeros(256, dtype = torch.float64)
    lookup[codes.long()] = values
    full = want_scale.repeat_interleave(block[0], 1)[:, : shape[1]].repeat_interleave(block[1], 2)[:, :, : shape[2]]
    y = rows.double() / full
    # Compared as values: -0 and +0 are one value.
    bad = lookup[param.data.long()] != lookup[want_codes.long()]
    got_v, want_v = lookup[param.data[bad].long()], lookup[want_codes[bad].long()]
    mid = (got_v + want_v) / 2
    assert bool(((y[bad] - mid).abs() <= y[bad].abs() * 2 ** -21).all())
    assert bad.double().mean().item() < 1e-3
    dense = param.dequantize(torch.float64, transpose = False)
    good = ~bad
    torch.testing.assert_close(dense[good], want_dense[good], rtol = 2 ** -20, atol = 1e-30)
    # half an e4m3 step: 2^-4 relative to the value, plus 2^-10 * scale near zero.
    err = (dense - rows.double()).abs()
    assert bool((err <= rows.double().abs() * 2 ** -4 + full * 2 ** -10 + 1e-30).all())


def _check_fp8_block_scratch(pe, device, dtype):
    rows = torch.randn(9, 512, 512, dtype = dtype, device = device)
    rows[0, :128, :128] = 0
    before = rows.clone()
    ref = pe.quantize_experts_fp8_block(rows.float())
    if rows.is_cuda:
        torch.cuda.synchronize(rows.device)
        torch.cuda.reset_peak_memory_stats(rows.device)
        start = torch.cuda.memory_allocated(rows.device)
    got = pe.quantize_experts_fp8_block(rows)
    if rows.is_cuda:
        peak = torch.cuda.max_memory_allocated(rows.device) - start
        # Includes the final codes and scales. The old path retained three
        # full fp32 chunks for the input, quotient and clamped quotient.
        assert peak < 2 * 8 * 512 * 512 * 4
    assert torch.equal(rows, before)
    assert torch.equal(got.data, ref.data)
    assert torch.equal(got.packed_scales, ref.packed_scales)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_fp8_block_low_precision_input_scratch(device, dtype):
    _check_fp8_block_scratch(pe, device, dtype)


def _check_scale_grad_and_source(pe, device, dtype):
    rows = torch.ones(2, 17, 32, dtype = dtype, device = device, requires_grad = True)
    before = rows.detach().clone()
    ref = rows.detach().float().requires_grad_()
    param = pe.quantize_experts_fp8_block(rows, block = (1, 32))
    (param.packed_scales * 3.25).sum().backward()
    ((ref.abs().amax(-1) / 448) * 3.25).sum().backward()
    assert torch.equal(rows.grad, ref.grad.to(dtype))
    assert torch.equal(rows, before)
    pe.quantize_experts_fp8_block(rows.detach(), block = (1, 32))
    assert torch.equal(rows, before)


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_scale_grad_and_aliased_fp32_source(device, dtype):
    _check_scale_grad_and_source(pe, device, dtype)


def test_transposed_stack_round_trips_its_logical_layout():
    g = torch.Generator().manual_seed(0)
    logical = torch.randn((2, 128, 256), generator = g).to(torch.bfloat16)
    param = pe.quantize_experts_fp8_block(logical.transpose(-2, -1), torch.bfloat16, transposed = True)
    assert param.packed_transposed and tuple(param._original_shape) == (2, 128, 256)
    back = param.dequantize(torch.float32)
    assert tuple(back.shape) == (2, 128, 256)
    assert (back - logical.float()).abs().max() <= logical.float().abs().max() * 2 ** -4


class _Experts(nn.Module):
    def __init__(self, E, hidden, inter):
        super().__init__()
        g = torch.Generator().manual_seed(hidden)
        self.num_experts, self.hidden_dim, self.intermediate_dim = E, hidden, inter
        self.gate_up_proj = nn.Parameter((torch.randn(E, 2 * inter, hidden, generator = g) * 0.05).bfloat16(), requires_grad = False)
        self.down_proj = nn.Parameter((torch.randn(E, hidden, inter, generator = g) * 0.05).bfloat16(), requires_grad = False)
        self.act_fn = F.silu


_Experts.__name__ = "Qwen3MoeExperts"


def test_quantize_moe_expert_stacks_fp8_block():
    model = nn.ModuleDict({"a": _Experts(4, 128, 64), "ragged": _Experts(2, 40, 72)})
    dense = {k: (m.gate_up_proj.detach().clone(), m.down_proj.detach().clone()) for k, m in model.items()}
    summary = {}
    assert "fp8_block" in pe.EXPERTS_QUANTIZE_FORMATS
    assert pe.quantize_moe_expert_stacks(model, "fp8_block", summary = summary) == 4
    assert summary["dense"] == {}
    for key, experts in model.items():
        for param, before in zip((experts.gate_up_proj, experts.down_proj), dense[key]):
            assert type(param) is pe.Fp8BlockExpertParam and not param.requires_grad
            assert tuple(param._original_shape) == tuple(before.shape)
            back = param.dequantize(torch.float32)
            assert (back - before.float()).abs().max() <= before.float().abs().max() * 2 ** -4


def test_env_accepts_fp8_block(monkeypatch):
    monkeypatch.setenv(pe.EXPERTS_QUANTIZE_ENV, "fp8_block")
    assert pe.experts_quantize_format() == "fp8_block"
