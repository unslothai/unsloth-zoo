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

"""CPU chunked log-prob scorer (TRL fused LM head twin) with a -inf head bias (masked vocabulary rows): a masked
token has p = 0, adds 0 to the entropy and gets 0 gradient, instead of 0 * -inf = NaN. Frozen head (the chunked
autograd Function) and trainable head (checkpointed pieces), a masked target row included."""

import pytest
import torch

from unsloth_zoo.cpu.ops import cpu_chunked_log_probs

V, H, N = 300, 16, 12
NEG = float("-inf")


def _inputs(head_grad):
    g = torch.Generator().manual_seed(0)
    hidden = torch.randn(N, H, generator = g, dtype = torch.float64)
    weight = torch.randn(V, H, generator = g, dtype = torch.float64) / 2
    bias = torch.randn(V, generator = g, dtype = torch.float64) / 4
    bias[40:200] = NEG  # a run of masked rows
    bias[torch.arange(3, V, 17)] = NEG  # scattered masked rows
    targets = torch.randint(0, V, (N,), generator = g)
    targets[torch.isneginf(bias[targets])] = 250  # finite targets ...
    targets[1] = 3  # ... except one masked target
    hidden, weight, bias = hidden.float(), weight.float(), bias.float()
    hidden.requires_grad_(True)
    weight.requires_grad_(head_grad)
    bias.requires_grad_(head_grad)
    return hidden, weight, bias, targets


def _oracle(hidden, weight, bias, targets, temperature):
    """fp64 entropy over the unmasked vocabulary only, and d(entropy + log p)/d hidden."""
    keep = ~torch.isneginf(bias)
    h = hidden.detach().double().requires_grad_(True)
    z = (h @ weight.detach().double()[keep].t() + bias.detach().double()[keep]) / temperature
    log_p = torch.log_softmax(z, -1)
    entropy = -(log_p.exp() * log_p).sum(-1)
    (entropy.sum()).backward()
    return entropy.detach(), h.grad


@pytest.mark.parametrize("head_grad", [False, True])
def test_masked_vocab_rows_give_finite_entropy_and_grad(head_grad):
    temperature = 0.7
    hidden, weight, bias, targets = _inputs(head_grad)
    log_probs, entropy, *_ = cpu_chunked_log_probs(hidden, weight, bias, targets, temperature, None,
                                                   outputs = ("entropy",))
    assert torch.isfinite(entropy).all(), entropy
    assert torch.isneginf(log_probs[1]) and torch.isfinite(log_probs[torch.arange(N) != 1]).all()
    ref_entropy, ref_grad = _oracle(hidden, weight, bias, targets, temperature)
    torch.testing.assert_close(entropy.detach().double(), ref_entropy, rtol = 1e-5, atol = 1e-5)
    entropy.sum().backward()
    assert torch.isfinite(hidden.grad).all()
    torch.testing.assert_close(hidden.grad.double(), ref_grad, rtol = 1e-4, atol = 1e-5)
    if head_grad:
        assert torch.isfinite(weight.grad).all()
        # Masked head rows get exactly 0 gradient from the entropy.
        assert (weight.grad[torch.isneginf(bias)] == 0).all()
