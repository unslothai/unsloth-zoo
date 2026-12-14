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

"""Entropy of softmax(logits) with -inf logits (masked tokens): p = 0 contributes 0, not 0 * -inf = NaN.
Finite logits give the same bits as the unclamped formula. CPU only."""

import inspect
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

import unsloth_zoo.rl_replacements as rr  # noqa: E402
from unsloth_zoo.fused_losses import fused_linear as fl  # noqa: E402

NEG = float("-inf")


def _raw_logits_entropies(entropy_bonus_on, temperature):
    src = inspect.getsource(rr.grpo_accumulated_loss)
    start = src.rindex("\n", 0, src.index("def _raw_logits_entropies(")) + 1
    end = src.rindex("\n", 0, src.index("import math\n", start)) + 1
    ns = {"torch": torch, "_entropy_bonus_on": entropy_bonus_on, "temperature": temperature}
    exec(textwrap.dedent(src[start:end]), ns)
    return ns["_raw_logits_entropies"]


def _masked_logits(seed = 0, V = 33):
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn(2, 4, V, generator = gen, dtype = torch.float32) * 3
    mask = torch.rand(2, 4, V, generator = gen) < 0.3
    mask[..., 0] = False  # every row keeps a finite logit
    return logits.masked_fill(mask, NEG), mask


def _oracle(logits, temperature):
    # Entropy over the unmasked tokens only, in fp64.
    keep = torch.isfinite(logits)
    log_p = torch.log_softmax(logits.double() / temperature, dim = -1)
    return -torch.where(keep, log_p.exp() * log_p, torch.zeros_like(log_p)).sum(-1)


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_bonus_entropy_and_gradient_with_neg_inf_logits(temperature):
    logits, mask = _masked_logits()
    logits.requires_grad_(True)
    weights = torch.randn(2, 4, generator = torch.Generator().manual_seed(1))
    out = _raw_logits_entropies(True, temperature)(logits)
    (out * weights).sum().backward()
    assert torch.isfinite(out).all(), out
    assert torch.isfinite(logits.grad).all()
    assert torch.allclose(out.double(), _oracle(logits.detach(), temperature), rtol = 1e-5, atol = 1e-5)
    assert (logits.grad[mask] == 0).all()
    # Kept tokens: dH/dz_i = -p_i (log p_i + H) / T in fp64.
    log_p = torch.log_softmax(logits.detach().double() / temperature, dim = -1)
    H = _oracle(logits.detach(), temperature).unsqueeze(-1)
    ref = -log_p.exp() * (log_p + H) / temperature * weights.double().unsqueeze(-1)
    assert torch.allclose(logits.grad[~mask].double(), ref[~mask], rtol = 1e-4, atol = 1e-6)


def test_mask_only_entropy_with_neg_inf_logits():
    logits, _ = _masked_logits(seed = 3)
    out = _raw_logits_entropies(False, 1.0)(logits)
    assert torch.isfinite(out).all(), out
    assert torch.allclose(out.double(), _oracle(logits, 1.0), rtol = 1e-5, atol = 1e-5)


@pytest.mark.parametrize("entropy_bonus_on", [True, False])
def test_finite_logits_are_bit_identical(entropy_bonus_on):
    gen = torch.Generator().manual_seed(5)
    logits = torch.randn(3, 5, 41, generator = gen) * 6
    out = _raw_logits_entropies(entropy_bonus_on, 0.9)(logits)
    log_p = torch.log_softmax(logits / 0.9, dim = -1)
    assert torch.equal(out, -(log_p.exp() * log_p).sum(-1))


def test_fused_linear_torch_entropy_and_grad_with_neg_inf_bias():
    gen = torch.Generator().manual_seed(7)
    R, V = 6, 29
    x = torch.randn(R, V, generator = gen, dtype = torch.float32) * 3
    bias = torch.zeros(V)
    bias[[2, 9, 17]] = NEG  # a vocab mask carried by the head bias
    tgt = torch.randint(0, V, (R,), generator = gen)
    tgt[tgt == 2] = 3
    tgt[tgt == 9] = 3
    tgt[tgt == 17] = 3
    out, z, lse, valid = fl._torch_forward(x, bias, tgt, 1.0, 1.0, 0.0, None, (True, False, True, False))
    assert torch.isfinite(out["ent"]).all(), out["ent"]
    assert torch.allclose(out["ent"].double(), _oracle(x + bias, 1.0), rtol = 1e-5, atol = 1e-5)
    finite = fl._torch_forward(x, None, tgt, 1.0, 1.0, 0.0, None, (True, False, True, False))[0]
    log_p = torch.log_softmax(x.double(), -1)
    assert torch.allclose(finite["ent"].double(), -(log_p.exp() * log_p).sum(-1), rtol = 1e-5, atol = 1e-5)
    ge = torch.randn(R, generator = gen)
    dz = fl._torch_dz(x, bias, tgt, out["lse"], out["lpt"], 1.0, 1.0, 0.0, torch.ones(R), 1.0, 0.0,
                      ge = ge, ent = out["ent"])
    assert torch.isfinite(dz).all()
    assert (dz[:, [2, 9, 17]] == 0).all()


@pytest.mark.parametrize("compiled", [True, False])
def test_recompute_entropy_and_grad_with_neg_inf_bias(compiled):
    fn = rr.chunked_hidden_states_selective_log_softmax_recompute
    old = getattr(fn, "_use_compiled", True)
    fn._use_compiled = compiled
    try:
        gen = torch.Generator().manual_seed(11)
        H, V = 8, 23
        states = torch.randn(2, 3, H, generator = gen, requires_grad = True)
        head = torch.randn(V, H, generator = gen)
        bias = torch.zeros(V)
        bias[[1, 8, 15]] = NEG
        index = torch.randint(2, 8, (2, 3), generator = gen)
        logps, ent = fn(states, head, index, 2, lm_head_bias = bias, return_entropy = True, fused_linear = False,
                        fp32_lm_head = False, fp32_lm_head_cuda = False)
        assert torch.isfinite(ent).all(), ent
        assert torch.allclose(ent.double(), _oracle(states.detach() @ head.t() + bias, 1.0), rtol = 1e-5, atol = 1e-5)
        (logps.sum() + ent.sum()).backward()
        assert torch.isfinite(states.grad).all()
    finally:
        fn._use_compiled = old
