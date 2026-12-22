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

"""The raw logits entropy backward reuses its log_softmax tile in place when no graph is built: same bits as
the out of place formula, fewer fp32 tiles per slice, and create_graph still differentiates through it."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

import unsloth_zoo.rl_replacements as rr


def _reference_grad(logits, grad_output, temperature):
    # The previous out of place backward, slice by slice.
    flat = logits.reshape(-1, logits.shape[-1])
    out, clamp = rr.grpo_raw_entropy_rows(flat, temperature)
    grad = grad_output.reshape(-1).to(torch.float32)
    log_p = torch.log_softmax(flat.to(torch.float32) / temperature, dim = -1)
    if clamp:
        log_p.clamp_(min = rr._FP32_MIN)
    scale = (grad / -temperature).unsqueeze(-1)
    return (log_p.exp() * (log_p + out.unsqueeze(-1)) * scale).to(logits.dtype).reshape(logits.shape)


def _inputs(dtype, noncontig, neg_inf):
    g = torch.Generator().manual_seed(0)
    full = torch.randn(2, 7, 2 * 263, generator = g, dtype = torch.float64) * 5
    if neg_inf:
        full[..., 4::18] = -float("inf")
    logits = (full[..., ::2] if noncontig else full[..., :263].contiguous()).to(dtype)
    grad_output = torch.linspace(-1.0, 2.0, 14, dtype = torch.float32).reshape(2, 7)
    grad_output[0, ::3] = 0.0
    return logits, grad_output


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("noncontig", [False, True])
@pytest.mark.parametrize("neg_inf", [False, True])
@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_backward_bitwise_equal_to_out_of_place(dtype, noncontig, neg_inf, temperature):
    logits, grad_output = _inputs(dtype, noncontig, neg_inf)
    saved = logits.clone()
    x = logits.clone().requires_grad_(True) if not noncontig else logits.detach().requires_grad_(True)
    entropy = rr.grpo_raw_logits_entropy(x, temperature)
    (grad,) = torch.autograd.grad(entropy, x, grad_output)
    assert torch.equal(x.detach(), saved)
    assert grad.dtype == dtype
    assert torch.equal(grad, _reference_grad(saved, grad_output, temperature))
    assert not grad.isnan().any()


def test_create_graph_keeps_the_out_of_place_path():
    # The backward is built from autograd ops when a graph is requested, with the saved entropy as a constant.
    logits, grad_output = _inputs(torch.float64, False, False)
    x = logits.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(rr.grpo_raw_logits_entropy(x, 0.7), x, grad_output, create_graph = True)
    assert grad.requires_grad
    (second,) = torch.autograd.grad(grad.pow(2).sum(), x)
    z = logits.clone().requires_grad_(True)
    out = rr.grpo_raw_entropy_rows(logits.reshape(-1, logits.shape[-1]), 0.7)[0].reshape(grad_output.shape)
    log_p = torch.log_softmax(z.to(torch.float32) / 0.7, -1)
    g_ref = (log_p.exp() * (log_p + out.unsqueeze(-1)) * (grad_output / -0.7).unsqueeze(-1)).to(z.dtype)
    (second_ref,) = torch.autograd.grad(g_ref.pow(2).sum(), z)
    assert torch.equal(grad.detach(), g_ref.detach())
    assert torch.equal(second, second_ref)
    assert torch.isfinite(second).all() and second.abs().sum() > 0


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


def test_backward_peak_drops_to_two_fp32_tiles():
    rows, vocab = 64, 8192
    x = torch.randn(rows, vocab, dtype = torch.float32, requires_grad = True)
    entropy = rr.grpo_raw_logits_entropy(x, 0.7)
    go = torch.ones(rows)
    torch.autograd.grad(entropy, x, go, retain_graph = True)
    peak = _peak_bytes(lambda: torch.autograd.grad(entropy, x, go, retain_graph = True))
    tile = rows * vocab * 4
    # grad_logits + log_p + exp(log_p); the out of place product held two more fp32 tiles.
    assert peak <= 3 * tile + (1 << 16), (peak, tile)


def test_forward_peak_drops_to_two_fp32_tiles():
    rows, vocab = 64, 8192
    x = torch.randn(rows, vocab, dtype = torch.bfloat16, requires_grad = True)
    rr.grpo_raw_logits_entropy(x, 0.7)
    peak = _peak_bytes(lambda: rr.grpo_raw_logits_entropy(x, 0.7))
    tile = rows * vocab * 4
    # log_p and its exponential; the product should not allocate a third fp32 tile.
    assert peak <= 2 * tile + (1 << 16), (peak, tile)
