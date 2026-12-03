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

"""Entropy bonus on GRPO's raw-logits path: the recomputing op against an fp64 oracle, and what it saves."""

import inspect
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

import unsloth_zoo.rl_replacements as rr


def _oracle(logits, temperature):
    log_p = torch.log_softmax(logits.double() / temperature, dim = -1)
    return -(log_p.exp() * log_p).sum(-1)


def _raw_logits_entropies(entropy_bonus_on, temperature):
    # The helper exactly as grpo_accumulated_loss defines it.
    src = inspect.getsource(rr.grpo_accumulated_loss)
    start = src.rindex("\n", 0, src.index("def _raw_logits_entropies(")) + 1
    end = src.rindex("\n", 0, src.index("import math\n", start)) + 1
    ns = {"torch": torch, "_entropy_bonus_on": entropy_bonus_on, "temperature": temperature}
    exec(textwrap.dedent(src[start:end]), ns)
    return ns["_raw_logits_entropies"]


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_value_and_gradient_match_the_fp64_oracle(temperature):
    torch.manual_seed(0)
    logits = (torch.randn(2, 5, 97, dtype = torch.float64) * 4).requires_grad_(True)
    weights = torch.randn(2, 5, dtype = torch.float64)
    out = _raw_logits_entropies(True, temperature)(logits)
    (out * weights).sum().backward()
    ref_logits = logits.detach().clone().requires_grad_(True)
    ref = _oracle(ref_logits, temperature)
    (ref * weights).sum().backward()
    assert out.shape == (2, 5) and out.dtype == torch.float32
    assert torch.allclose(out.double(), ref, rtol = 1e-6, atol = 1e-6)
    assert torch.allclose(logits.grad, ref_logits.grad, rtol = 1e-5, atol = 1e-7)


def test_bf16_logits_get_a_bf16_gradient_close_to_the_oracle():
    torch.manual_seed(1)
    logits = (torch.randn(4, 300) * 3).to(torch.bfloat16).requires_grad_(True)
    _raw_logits_entropies(True, 0.9)(logits).sum().backward()
    ref_logits = logits.detach().double().requires_grad_(True)
    _oracle(ref_logits, 0.9).sum().backward()
    assert logits.grad.dtype == torch.bfloat16
    assert torch.allclose(logits.grad.double(), ref_logits.grad, rtol = 2e-2, atol = 1e-3)


def test_only_the_logits_are_kept_for_backward():
    rows, V = 64, 4096
    logits = torch.randn(rows, V, dtype = torch.bfloat16, requires_grad = True)
    saved = []

    def pack(t):
        saved.append(t)
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = _raw_logits_entropies(True, 1.0)(logits)
    big = sum(t.numel() * t.element_size() for t in saved if t.numel() >= rows * V and t.data_ptr() != logits.data_ptr())
    # Plain autograd kept fp32 log_softmax and its exp: 8 bytes per vocab entry beyond the logits.
    assert big == 0, [(tuple(t.shape), t.dtype) for t in saved]
    out.sum().backward()
    assert logits.grad is not None and torch.isfinite(logits.grad.float()).all()


def test_mask_only_entropies_stay_without_a_graph():
    logits = torch.randn(3, 50, requires_grad = True)
    out = _raw_logits_entropies(False, 1.0)(logits)
    assert not out.requires_grad
    assert torch.allclose(out.double(), _oracle(logits.detach(), 1.0), atol = 1e-5)
