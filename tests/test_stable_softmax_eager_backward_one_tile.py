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

"""The eager cross entropy row backward works in one private accumulation dtype tile: same bits as the
out of place formula, the saved logits are never written, and the extra vocab tiles are gone."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

from unsloth_zoo.fused_losses import stable_softmax as ss


def _reference(chunk, target, logp, lse_c, m, grad_nll):
    p = torch.exp((chunk.to(logp.dtype) - m.unsqueeze(-1)) - lse_c.unsqueeze(-1))
    p.scatter_(-1, target.unsqueeze(-1), torch.expm1(logp).unsqueeze(-1))
    return p.mul_(grad_nll.to(logp.dtype).unsqueeze(-1)).to(chunk.dtype)


def _inputs(dtype, noncontig, neg_inf):
    g = torch.Generator().manual_seed(0)
    full = torch.randn(9, 2 * 257, generator = g, dtype = torch.float64) * 6
    if neg_inf:
        full[:, 6::22] = -float("inf")
    chunk = (full[:, ::2] if noncontig else full[:, :257].contiguous()).to(dtype)
    target = torch.randint(0, 257, (9,), generator = g)
    target[(target % 11) == 3] = 0
    return chunk, target


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("noncontig", [False, True])
@pytest.mark.parametrize("neg_inf", [False, True])
def test_bitwise_equal_to_out_of_place_and_input_untouched(dtype, noncontig, neg_inf):
    chunk, target = _inputs(dtype, noncontig, neg_inf)
    logp, lse_c, m = ss._rows_forward_eager(chunk, target)
    grad_nll = torch.linspace(0.0, 2.0, 9, dtype = logp.dtype)
    saved = chunk.clone()
    got = ss._rows_backward_eager(chunk, target, logp, lse_c, m, grad_nll)
    assert torch.equal(chunk, saved)
    want = _reference(chunk, target, logp, lse_c, m, grad_nll)
    assert got.dtype == chunk.dtype
    assert torch.equal(got, want)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_cross_entropy_rows_matches_fp64_oracle_and_keeps_logits(dtype):
    chunk, target = _inputs(dtype, False, True)
    target[::4] = -100
    logits = chunk.clone().requires_grad_(True)
    nll = ss.cross_entropy_rows(logits, target)
    nll.sum().backward()
    assert torch.equal(logits.detach(), chunk)
    z = chunk.double().requires_grad_(True)
    keep = target != -100
    (torch.nn.functional.cross_entropy(z, torch.where(keep, target, 0), reduction = "none") * keep).sum().backward()
    tol = 1e-6 if dtype == torch.float32 else 2e-2
    assert torch.allclose(logits.grad.double(), z.grad, atol = tol, rtol = 0)


def _peak_bytes(fn):
    from torch.profiler import ProfilerActivity, profile
    with profile(activities = [ProfilerActivity.CPU], profile_memory = True) as prof:
        fn()
    events = sorted((e for e in prof.profiler.kineto_results.events() if e.name() == "[memory]"),
                    key = lambda e: e.start_ns())
    current = peak = 0
    for event in events:
        current += event.nbytes()
        peak = max(peak, current)
    return peak


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_backward_peak_is_one_accumulation_tile(dtype):
    rows, vocab = 64, 8192
    chunk = torch.randn(rows, vocab).to(dtype)
    target = torch.randint(0, vocab, (rows,))
    logp, lse_c, m = ss._rows_forward_eager(chunk, target)
    grad_nll = torch.ones(rows, dtype = logp.dtype)
    ss._rows_backward_eager(chunk, target, logp, lse_c, m, grad_nll)
    peak = _peak_bytes(lambda: ss._rows_backward_eager(chunk, target, logp, lse_c, m, grad_nll))
    tile = rows * vocab * 4
    # One fp32 tile plus, for half logits, the cast back; the out of place formula held two fp32 tiles at once.
    budget = tile + (rows * vocab * chunk.element_size() if dtype != torch.float32 else 0) + (1 << 16)
    assert peak <= budget, (peak, budget)
