# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Frozen ModuleList builders (transformers<5 grouped MoE): the 16-bit gate/up stack is one torch.stack of the
alternating gate / up weights, bitwise the per-expert cat + stack reference without a second full copy of the stack.
The bitsandbytes decode fallback and the down stack keep their builders (checked bitwise only)."""
import pytest
import torch
import torch.nn as nn

from unsloth_zoo.temporary_patches import moe_grouped_modulelist as mgm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

QWEN = mgm._BLOCK_SPECS["Qwen3MoeSparseMoeBlock"]
MIXTRAL = mgm._BLOCK_SPECS["MixtralSparseMoeBlock"]
E, HIDDEN, INTER = 16, 512, 256


def _lin(n_in, n_out, quant, seed):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(n_out, n_in, generator=g) * 0.02
    if not quant:
        lin = nn.Linear(n_in, n_out, bias=False)
        lin.weight = nn.Parameter(w.to(torch.bfloat16), requires_grad=False)
        return lin.cuda()
    bnb = pytest.importorskip("bitsandbytes")
    lin = bnb.nn.Linear4bit(n_in, n_out, bias=False, compute_dtype=torch.bfloat16, quant_type="nf4")
    lin.weight = bnb.nn.Params4bit(w.to(torch.bfloat16), requires_grad=False, quant_type="nf4")
    return lin.cuda()


def _experts(spec, quant):
    out = nn.ModuleList()
    for e in range(E):
        ex = nn.Module()
        setattr(ex, spec[0], _lin(HIDDEN, INTER, quant, 3 * e))
        setattr(ex, spec[1], _lin(HIDDEN, INTER, quant, 3 * e + 1))
        setattr(ex, spec[2], _lin(INTER, HIDDEN, quant, 3 * e + 2))
        out.append(ex)
    return out


def _reference(experts, spec, dtype):
    projs = mgm._expert_projs(experts, spec)
    gu = torch.stack([torch.cat((mgm._expert_weight(g, dtype), mgm._expert_weight(u, dtype)), dim=0)
                      for g, u in zip(projs.gate, projs.up)]).transpose(1, 2)
    dn = torch.stack([mgm._expert_weight(d, dtype) for d in projs.down]).transpose(1, 2)
    return gu, dn


def _peak_extra(fn):
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    return out, torch.cuda.max_memory_allocated() - base


@pytest.mark.parametrize("quant", [False, True], ids=["bf16", "nf4_fallback"])
@pytest.mark.parametrize("spec", [QWEN, MIXTRAL], ids=["qwen3", "mixtral"])
def test_stacks_bitwise_and_single_copy(spec, quant, monkeypatch):
    if quant and not mgm.HAS_BNB:
        pytest.skip("bitsandbytes not installed: the NF4 decode-fallback case dequantizes through it")
    # The pointer-table kernel declines: the per-expert bitsandbytes decode path runs.
    monkeypatch.setattr(mgm, "_nf4_stack", lambda *args, **kwargs: None)
    experts = _experts(spec, quant)
    dtype = torch.bfloat16
    ref_gu, ref_dn = _reference(experts, spec, dtype)
    for build, ref in ((mgm._build_gate_up_stack, ref_gu), (mgm._build_down_stack, ref_dn)):
        got, extra = _peak_extra(lambda: build(experts, spec, dtype))
        assert got.shape == ref.shape and got.dtype == ref.dtype and got.stride() == ref.stride()
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16))
        if build is mgm._build_gate_up_stack and not quant:
            out_bytes = got.numel() * got.element_size()
            # The stack plus allocator rounding: no second full copy.
            assert extra <= out_bytes + (1 << 20), (extra, out_bytes)
