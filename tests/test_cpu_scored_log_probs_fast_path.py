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

"""Frozen-head CPU log-probs: no-grad scoring (reference / old-policy log-probs) takes the buffer-reusing
log_softmax path and matches the float64 reference and the gradient path; both use 256+ row chunks."""

import os

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

import pytest
import torch

from unsloth_zoo.cpu import ops


def _reference(hidden, weight, bias, targets, temperature, softcap, scale, dtype):
    # Same rounding of the logits to the head dtype, then float64.
    logits = (hidden.to(dtype) @ weight.to(dtype).t()).double()
    if bias is not None:
        logits = logits + bias.to(dtype).double()
    logits = logits * scale
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    logits = logits / temperature
    log_probs = torch.log_softmax(logits, -1).gather(-1, targets[:, None]).squeeze(-1)
    return log_probs, logits.mean(-1), logits.argmax(-1) == targets


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bias, softcap, scale, temperature", [
    (False, None, 1.0, 1.0), (True, 30.0, 0.5, 0.7), (False, None, 1.0, 0.9),
])
def test_no_grad_scoring_matches_reference(dtype, bias, softcap, scale, temperature, monkeypatch):
    torch.manual_seed(0)
    n, hdim, vocab = 37, 16, 300
    hidden = torch.randn(n, hdim)
    weight = torch.randn(vocab, hdim) * 0.5
    b = torch.randn(vocab) if bias else None
    if bias:
        b[5] = float("-inf")  # a masked token keeps a -inf log-prob, finite elsewhere
    targets = torch.randint(0, vocab, (n,))
    targets[0] = 5 if bias else targets[0]
    calls = []
    original = ops._scored_log_probs
    monkeypatch.setattr(ops, "_scored_log_probs", lambda *a: calls.append(1) or original(*a))
    monkeypatch.setenv("UNSLOTH_CPU_CE_CHUNK_ELEMENTS", str(8 * vocab))  # several chunks and a ragged last one
    with torch.no_grad():
        lp, ent, sq, mean, top1 = ops.cpu_chunked_log_probs(
            hidden.to(dtype), weight.to(dtype), b.to(dtype) if bias else None, targets, temperature, None,
            final_logit_softcapping = softcap, logit_scale = scale, outputs = ("mean_logits", "is_top1"))
    assert calls, "no-grad scoring did not take the fast path"
    assert ent is None and sq is None and lp.dtype == torch.float32
    ref_lp, ref_mean, ref_top1 = _reference(hidden, weight, b, targets, temperature, softcap, scale, dtype)
    finite = torch.isfinite(ref_lp)
    assert torch.equal(finite, torch.isfinite(lp))
    torch.testing.assert_close(lp[finite].double(), ref_lp[finite], atol = 2e-5, rtol = 1e-5)
    torch.testing.assert_close(mean.double(), ref_mean, atol = 2e-5, rtol = 1e-5)
    assert torch.equal(top1, ref_top1)
    # The gradient path (hidden requires grad) returns the same log-probs within float32 rounding.
    grad_lp = ops.cpu_chunked_log_probs(
        hidden.to(dtype).requires_grad_(), weight.to(dtype), b.to(dtype) if bias else None, targets, temperature, None,
        final_logit_softcapping = softcap, logit_scale = scale, outputs = ())[0].detach()
    torch.testing.assert_close(lp[finite], grad_lp[finite], atol = 2e-5, rtol = 1e-5)


@pytest.mark.parametrize("hidden_grad", [False, True])
def test_frozen_head_chunk_floor(monkeypatch, hidden_grad):
    """Without the env override a frozen head (no-grad scoring and the policy's hidden-gradient pass) scores
    max(_SCORE_MIN_ROWS, _SCORE_CHUNK_ELEMENTS // V) rows per GEMM, not the trainable head's 16M-element budget."""
    monkeypatch.delenv("UNSLOTH_CPU_CE_CHUNK_ELEMENTS", raising = False)
    vocab = 16 * 1024 * 1024 // 64 + 1  # the gradient path's budget would allow only 63 rows
    hidden, weight = torch.randn(400, 4), torch.randn(vocab, 4)
    rows = []
    real_mm = torch.mm

    def counting_mm(a, b, *args, **kwargs):
        rows.append(a.shape[0])
        return real_mm(a, b, *args, **kwargs)

    monkeypatch.setattr(torch, "mm", counting_mm)
    hidden.requires_grad_(hidden_grad)
    with torch.set_grad_enabled(hidden_grad):
        ops.cpu_chunked_log_probs(hidden, weight, None, torch.zeros(400, dtype = torch.long), 1.0, None, outputs = ())
    assert rows and rows[0] == min(400, max(ops._SCORE_MIN_ROWS, ops._SCORE_CHUNK_ELEMENTS // vocab)) > 63


def test_entropy_or_grad_keeps_the_gradient_path(monkeypatch):
    monkeypatch.setattr(ops, "_scored_log_probs", lambda *a: pytest.fail("fast path taken"))
    hidden, weight, targets = torch.randn(5, 8), torch.randn(20, 8), torch.randint(0, 20, (5,))
    with torch.no_grad():
        ops.cpu_chunked_log_probs(hidden, weight, None, targets, 1.0, None, outputs = ("entropy",))
    lp = ops.cpu_chunked_log_probs(hidden.requires_grad_(), weight, None, targets, 1.0, None, outputs = ())[0]
    lp.sum().backward()
    assert hidden.grad is not None
