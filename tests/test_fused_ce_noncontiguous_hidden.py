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

"""The legacy fused CE path (target_gb / n_chunks) must accept a non-contiguous hidden view (a batch-major
transpose of token-major states) and give the same loss and gradients as the contiguous copy."""

import pytest
import torch

from unsloth_zoo.fused_losses.cross_entropy_loss import unsloth_fused_ce_loss

T, B, H, V = 7, 2, 16, 32


def _run(hidden, weight, labels, **kwargs):
    hidden = hidden.detach().requires_grad_(True)
    weight = weight.detach().clone().requires_grad_(True)
    loss = unsloth_fused_ce_loss(None, hidden, weight, None, labels, torch_compile = False, **kwargs)
    loss.backward()
    return loss.detach(), hidden.grad, weight.grad


@pytest.mark.parametrize("kwargs", [dict(target_gb = 1), dict(target_gb = 1, n_chunks = 3), dict(overwrite = True)])
def test_legacy_fused_ce_transposed_hidden(kwargs):
    g = torch.Generator().manual_seed(0)
    token_major = torch.randn(T, B, H, generator = g)
    weight = torch.randn(V, H, generator = g)
    labels = torch.randint(0, V, (B, T), generator = g)
    hidden_view = token_major.clone().transpose(0, 1)
    assert not hidden_view.is_contiguous()

    ref_loss, ref_dh, ref_dw = _run(hidden_view.contiguous(), weight, labels, **dict(kwargs))
    loss, dh, dw = _run(hidden_view, weight, labels, **dict(kwargs))
    torch.testing.assert_close(loss, ref_loss)
    assert dh.shape == hidden_view.shape
    torch.testing.assert_close(dh, ref_dh)
    torch.testing.assert_close(dw, ref_dw)
