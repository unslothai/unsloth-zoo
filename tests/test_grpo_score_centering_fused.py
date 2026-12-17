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

"""Score centering scores the sampled token and the k head ids in one fused vocabulary pass
(UNSLOTH_GRPO_SCORE_CENTERING_FUSED, default on): same loss inputs and gradients as the two-pass path in fp64."""

import pytest
import torch

import unsloth_zoo.score_centering as _sc
from unsloth_zoo.fused_losses import fused_linear as _fl

import test_grpo_score_centering_packed as _packed

D64 = torch.float64


def _score_calls():
    return int(_fl.CALLS.get("score_logprobs", 0))


@pytest.mark.parametrize("packing, bins", [(False, None), (True, None), (True, [(0, 2), (2, 4)])])
def test_fused_head_matches_two_pass_loss_and_grads(monkeypatch, packing, bins):
    monkeypatch.setenv(_sc.SCORE_CENTERING_FUSED_ENV, "0")
    before = _score_calls()
    ref, ref_grads, _ = _packed._run(monkeypatch, packing = packing, bins = bins)
    assert _score_calls() == before, "the kill switch must keep the two-pass path"
    monkeypatch.setenv(_sc.SCORE_CENTERING_FUSED_ENV, "1")
    out, out_grads, _ = _packed._run(monkeypatch, packing = packing, bins = bins)
    assert _score_calls() > before, "the fused score pass did not run"
    mask = ref["mask"].to(torch.bool)
    torch.testing.assert_close(out["mask"], ref["mask"])
    # Both scorers return float32 log-probs: agreement to float32 rounding (a non-top head id is shifted by its
    # logit gap from the top one instead of normalized on its own).
    torch.testing.assert_close(out["new"].to(D64)[mask], ref["new"].to(D64)[mask], rtol = 2e-6, atol = 2e-6)
    torch.testing.assert_close(out["sc"].to(D64)[mask], ref["sc"].to(D64)[mask], rtol = 2e-6, atol = 2e-6)
    for a, b in zip(out_grads, ref_grads):
        torch.testing.assert_close(a, b, rtol = 2e-6, atol = 2e-6)


@pytest.mark.parametrize("softcap, mult, temp", [(0.0, 0.0, 1.0), (3.0, 0.5, 0.7)])
def test_fused_logps_and_head_match_full_softmax(softcap, mult, temp):
    g = torch.Generator().manual_seed(7)
    R, T, H, V, k = 2, 5, 8, 37, 4
    h = torch.randn(R, T, H, generator = g, dtype = D64, requires_grad = True)
    W = torch.randn(V, H, generator = g, dtype = D64)
    tgt = torch.randint(0, V, (R, T), generator = g)
    ids = torch.randint(0, V, (R, T, k), generator = g)
    ids[0, 1] = -1  # no head at this position
    ids[1, 2, 2:] = -1  # a short head
    got = _sc.grpo_fused_logps_and_head(h, W, tgt, ids, mult, 0.0, softcap, temp)
    assert got is not None
    logps, head = got
    z = h @ W.t()
    if mult:
        z = z * mult
    if softcap:
        z = softcap * torch.tanh(z / softcap)
    lsm = torch.log_softmax(z / temp, -1)
    want_logps = lsm.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    valid = ids >= 0
    want_head = torch.where(valid, lsm.gather(-1, ids.clamp_min(0)), torch.zeros((), dtype = D64))
    torch.testing.assert_close(logps, want_logps.float(), rtol = 1e-6, atol = 1e-6)
    torch.testing.assert_close(head, want_head.float(), rtol = 1e-6, atol = 1e-6)
    a = torch.randn(R, T, generator = g, dtype = D64)
    b = torch.randn(R, T, k, generator = g, dtype = D64)
    gh = torch.autograd.grad((logps.to(D64) * a).sum() + (head.to(D64) * b).sum(), h)[0]
    gw = torch.autograd.grad((want_logps * a).sum() + (want_head * b).sum(), h)[0]
    torch.testing.assert_close(gh, gw, rtol = 1e-5, atol = 1e-6)


def test_kill_switch_and_width_refusal(monkeypatch):
    h = torch.randn(1, 2, 4, dtype = D64)
    W = torch.randn(9, 4, dtype = D64)
    tgt = torch.zeros(1, 2, dtype = torch.long)
    ids = torch.zeros(1, 2, 3, dtype = torch.long)
    monkeypatch.setenv(_sc.SCORE_CENTERING_FUSED_ENV, "0")
    assert _sc.grpo_fused_logps_and_head(h, W, tgt, ids) is None
    monkeypatch.setenv(_sc.SCORE_CENTERING_FUSED_ENV, "1")
    assert _sc.grpo_fused_logps_and_head(torch.randn(1, 2, 9, dtype = D64), W, tgt, ids) is None
    monkeypatch.setenv("UNSLOTH_FUSED_LINEAR", "0")
    assert _sc.grpo_fused_logps_and_head(h, W, tgt, ids) is None
