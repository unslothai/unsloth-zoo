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

"""The MXFP4 stacked experts' LoRA delta runs in the routed rows' dtype with fp32 adapter masters: no fp32 copy of the
rows saved for backward, grouped GEMMs in bf16 (the dtype the Triton grouped GEMM gate admits), fp32 grads."""

import torch
import torch.nn as nn

import unsloth_zoo.mxfp4_stacked_experts as mse
from unsloth_zoo.temporary_patches import moe_utils as mu

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
E, H, R, N = 8, 256, 16, 512
ROWS_PER_EXPERT = 64


class _Stash(nn.Module):
    pass


def _case(seed = 0):
    g = torch.Generator().manual_seed(seed)
    counts = torch.full((E,), ROWS_PER_EXPERT)
    counts[1], counts[2] = 0, 2 * ROWS_PER_EXPERT
    ends = torch.cumsum(counts, 0, dtype = torch.int32).to(DEVICE)
    rows = torch.randn(int(counts.sum()), H, generator = g).to(DEVICE, torch.bfloat16)
    first = (torch.randn(E, H, R, generator = g) * 0.05).to(DEVICE).requires_grad_(True)
    second = (torch.randn(E, R, N, generator = g) * 0.05).to(DEVICE).requires_grad_(True)
    return rows, first, second, ends, counts


def _delta(rows, first, second, ends):
    module = _Stash()
    setattr(module, mu.moe_lora_stash_name("gate_up_proj"), (first, second, 2.0, E))
    return mse._lora_delta(module, "gate_up_proj", rows, ends)


def _reference(rows, first, second, counts):
    """fp64 per-expert (X @ A_e) @ B_e * scaling with its grads."""
    x = rows.detach().double().requires_grad_(True)
    a = first.detach().double().requires_grad_(True)
    b = second.detach().double().requires_grad_(True)
    outs, start = [], 0
    for e, c in enumerate(counts.tolist()):
        outs.append(x[start : start + c] @ a[e] @ b[e] * 2.0)
        start += c
    return torch.cat(outs), x, a, b


def test_delta_runs_in_the_rows_dtype(monkeypatch):
    print("mxfp4_stacked_experts imported from", mse.__file__)
    seen = []
    original = mu._grouped_mm_with_backward_fix

    def spy(inputs, weight, offsets):
        seen.append((inputs.dtype, weight.dtype))
        return original(inputs, weight, offsets)

    monkeypatch.setattr(mu, "_grouped_mm_with_backward_fix", spy)
    rows, first, second, ends, _ = _case()
    out = _delta(rows, first, second, ends)
    assert out.dtype == torch.bfloat16
    assert seen == [(torch.bfloat16, torch.bfloat16)] * 2, seen


def test_no_fp32_rows_copy_is_saved_for_backward():
    print("mxfp4_stacked_experts imported from", mse.__file__)
    rows, first, second, ends, _ = _case()
    rows.requires_grad_(True)
    saved = []

    def pack(t):
        saved.append((tuple(t.shape), t.dtype, t.numel() * t.element_size()))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        _delta(rows, first, second, ends)
    row_saves = [s for s in saved if s[0] == tuple(rows.shape)]
    assert row_saves and all(dtype == torch.bfloat16 for _, dtype, _ in row_saves), saved
    # The rows (the biggest saved tensor) are kept once, in bf16: in all less than the fp32 copy of them alone.
    total = sum(b for *_, b in saved)
    print("saved bytes", total, "fp32 rows copy", rows.numel() * 4)
    assert total < rows.numel() * 4, saved


def test_forward_and_backward_match_an_fp64_reference():
    print("mxfp4_stacked_experts imported from", mse.__file__)
    rows, first, second, ends, counts = _case()
    rows.requires_grad_(True)
    out = _delta(rows, first, second, ends)
    want, x, a, b = _reference(rows, first, second, counts)
    grad = torch.randn(out.shape, generator = torch.Generator().manual_seed(3)).to(DEVICE)
    out.float().backward(grad.to(out.dtype).float())
    want.backward(grad.to(torch.bfloat16).double())
    assert first.grad.dtype == torch.float32 and second.grad.dtype == torch.float32
    assert rows.grad.dtype == torch.bfloat16
    for got, ref in ((out, want), (rows.grad, x.grad), (first.grad, a.grad), (second.grad, b.grad)):
        err = (got.double() - ref).abs().max() / ref.abs().max()
        assert err < 2e-2, err
