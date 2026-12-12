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

"""fused_linear_grpo_loss(return_entropy = False) skips the entropy work with unchanged loss, logps and grads."""
import pytest
import torch

import unsloth_zoo.fused_losses.fused_grpo as fg
import unsloth_zoo.fused_losses.fused_linear as fl
import unsloth_zoo.rl_replacements as rr

B, T, H, V = 3, 7, 16, 37


def _inputs(dtype, seed = 0):
    g = torch.Generator().manual_seed(seed)
    hidden = torch.randn(B, T, H, generator = g).to(dtype)
    head = (torch.randn(V, H, generator = g) * 0.3).to(dtype)
    targets = torch.randint(0, V, (B, T), generator = g)
    mask = torch.ones(B, T, dtype = torch.bool)
    mask[0, 5:] = False
    mask[2, 2:] = False
    targets[1, 6] = -100  # an ignored target inside the mask
    old = -torch.rand(B, T, generator = g) * 2
    adv = torch.randn(B, generator = g)
    return hidden, head, targets, mask, old, adv


def _spy(monkeypatch):
    seen = {"want_ent": [], "ge": []}
    fwd, bwd = fl._row_forward, fl._row_backward

    def row_forward(*a, **k):
        seen["want_ent"].append(a[8][0])
        return fwd(*a, **k)

    def row_backward(*a, **k):
        seen["ge"].append(a[9] is not None)
        return bwd(*a, **k)

    monkeypatch.setattr(fl, "_row_forward", row_forward)
    monkeypatch.setattr(fl, "_row_backward", row_backward)
    return seen


def _run(dtype, train_head, decline, loss_type, monkeypatch = None):
    hidden, head, targets, mask, old, adv = _inputs(dtype)
    hidden.requires_grad_(True)
    head.requires_grad_(train_head)
    kw = dict(mask = mask, advantages = adv, old_logps = old, loss_type = loss_type, num_items_in_batch = 11,
              max_completion_length = T, temperature = 1.0, fp32_head_grad = True)
    if decline:
        loss, lp, en = fg.fused_linear_grpo_loss(hidden, head, targets, return_entropy = False, **kw)
        assert en is None
    else:
        loss, lp, en = fg.fused_linear_grpo_loss(hidden, head, targets, **kw)
        assert en is not None
    loss.backward()
    return loss.detach(), lp.detach(), hidden.grad, head.grad if train_head else None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("train_head", [False, True])
@pytest.mark.parametrize("loss_type", ["dapo", "grpo", "cispo", "sapo"])
@pytest.mark.parametrize("fwd_grad", [True, False])
def test_declined_entropy_is_bitwise_identical(monkeypatch, dtype, train_head, loss_type, fwd_grad):
    monkeypatch.setattr(fg, "GRPO_FWD_GRAD", fwd_grad)
    want = _run(dtype, train_head, False, loss_type)
    seen = _spy(monkeypatch)
    got = _run(dtype, train_head, True, loss_type)
    for a, b in zip(got, want):
        if b is None:
            assert a is None
        else:
            assert torch.equal(a, b)
    if fwd_grad:
        assert seen["want_ent"] and not any(seen["want_ent"])
        assert seen["ge"] and not any(seen["ge"])


def test_entropy_term_keeps_the_entropy_work(monkeypatch):
    hidden, head, targets, mask, old, adv = _inputs(torch.float32)
    seen = _spy(monkeypatch)
    loss, lp, en = fg.fused_linear_grpo_loss(hidden.requires_grad_(True), head, targets, mask = mask, advantages = adv,
                                             old_logps = old, entropy_coef = 0.01, return_entropy = False)
    loss.backward()
    assert en is not None and all(seen["want_ent"]) and all(seen["ge"])


def test_other_temperatures_keep_the_entropy_work(monkeypatch):
    hidden, head, targets, mask, old, adv = _inputs(torch.float32)
    seen = _spy(monkeypatch)
    loss, lp, en = fg.fused_linear_grpo_loss(hidden.requires_grad_(True), head, targets, mask = mask, advantages = adv,
                                             old_logps = old, temperature = 0.7, return_entropy = False)
    loss.backward()
    assert en is not None and all(seen["want_ent"]) and all(seen["ge"])


def test_trainer_adapter_declines_entropy_only_without_a_bonus(monkeypatch):
    calls = []
    real = fg.fused_linear_grpo_loss

    def spy(*a, **k):
        calls.append(k.get("return_entropy", True))
        return real(*a, **k)

    monkeypatch.setattr(fg, "fused_linear_grpo_loss", spy)
    hidden, head, targets, mask, old, adv = _inputs(torch.float32)
    rows, W = B, T
    items = [(hidden.reshape(-1, H).requires_grad_(True), targets.reshape(-1).clamp(min = 0), torch.arange(rows * W))]
    kw = dict(loss_type = "dapo", max_completion_length = W, num_items_in_batch = int(mask.sum()))
    m = mask.long()
    rr.grpo_fused_policy_loss(items, head, None, rows, W, old, None, None, targets, m, adv, 0.0, None, kw)
    rr.grpo_fused_policy_loss(items, head, None, rows, W, old, None, None, targets, m, adv, 0.0, None, kw,
                              None, -0.01 * m.float() / m.sum())
    assert calls == [False, True]


@pytest.mark.parametrize("loss_type", ["dapo", "cispo", "grpo"])
def test_trainer_adapter_runs_at_other_temperatures(loss_type):
    # The entropy work stays on here, without rebuilding the policy normaliser (num_items_in_batch is not forwarded).
    hidden, head, targets, mask, old, adv = _inputs(torch.float32)
    items = [(hidden.reshape(-1, H).requires_grad_(True), targets.reshape(-1).clamp(min = 0), torch.arange(B * T))]
    kw = dict(loss_type = loss_type, max_completion_length = T, num_items_in_batch = int(mask.sum()))
    m = mask.long()
    out = rr.grpo_fused_policy_loss(items, head, None, B, T, old, None, None, targets, m, adv, 0.0, None, kw,
                                    temperature = 0.7)
    ref = rr.grpo_fused_policy_loss(items, head, None, B, T, old, None, None, targets, m, adv, 0.0, None, kw,
                                    None, torch.zeros(B, T), temperature = 0.7)
    assert torch.equal(out[0], ref[0]) and torch.equal(out[-1], ref[-1])
