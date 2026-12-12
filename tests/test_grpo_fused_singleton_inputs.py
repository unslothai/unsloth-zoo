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

"""grpo_fused_policy_loss reuses a single deferred block (no copy of the hidden rows) with unchanged results."""
import pytest
import torch

import unsloth_zoo.fused_losses.fused_grpo as fg
import unsloth_zoo.rl_replacements as rr

ROWS, W, H, V = 4, 6, 16, 37


def _run(split, monkeypatch, dtype):
    g = torch.Generator().manual_seed(0)
    h0 = torch.randn(ROWS * W, H, generator = g).to(dtype).requires_grad_(True)
    head = (torch.randn(V, H, generator = g) * 0.3).to(dtype)
    targets = torch.randint(0, V, (ROWS * W,), generator = g)
    mask = torch.ones(ROWS, W, dtype = torch.long)
    mask[1, 4:] = 0
    old = -torch.rand(ROWS, W, generator = g) * 2
    adv = torch.randn(ROWS, generator = g)
    slots = torch.arange(ROWS * W)
    cut = [0, 2 * W, ROWS * W] if split else [0, ROWS * W]
    items = [(h0[a:b], targets[a:b], slots[a:b]) for a, b in zip(cut, cut[1:])]
    seen = []
    real = fg.fused_linear_grpo_loss

    def spy(hidden, *a, **k):
        seen.append(hidden.data_ptr())
        return real(hidden, *a, **k)

    monkeypatch.setattr(fg, "fused_linear_grpo_loss", spy)
    kw = dict(loss_type = "dapo", max_completion_length = W, num_items_in_batch = int(mask.sum()))
    out = rr.grpo_fused_policy_loss(items, head, None, ROWS, W, old, None, None, targets.view(ROWS, W), mask, adv,
                                    0.0, None, kw)
    out[0].backward()
    return out, h0.grad, seen[0] == h0.data_ptr()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_single_block_is_not_copied(monkeypatch, dtype):
    one, g1, shared = _run(False, monkeypatch, dtype)
    two, g2, shared2 = _run(True, monkeypatch, dtype)
    assert shared and not shared2
    assert torch.equal(g1, g2)
    for a, b in zip(one, two):
        if torch.is_tensor(b):
            assert torch.equal(a, b)
        else:
            assert a == b


def test_score_deferred_reuses_a_single_block():
    import inspect
    src = inspect.getsource(rr)
    assert "h = (items[0][0].contiguous() if _one else torch.cat([_x[0] for _x in items])).unsqueeze(0)" in src
