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

"""The cached CPU NF4 capability probe (cpu_bnb_4bit_supported) runs a real forward + backward on random layers.
Before, the first CPU load paid for it in the caller's RNG stream and grad mode: a first load under torch.no_grad()
cached "unsupported" and every later load_in_4bit = True load in the process went 16-bit, and the first seeded load
initialised a new head differently from every later load with the same seed."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tiny_qwen3 import tiny_snapshot  # noqa: E402


@pytest.fixture(autouse = True)
def _fresh_probe(monkeypatch):
    from unsloth_zoo.cpu import runtime

    monkeypatch.setenv("UNSLOTH_CPU_LOAD_IN_4BIT", "1")  # keep NF4 even though the tiny model fits in RAM
    runtime.cpu_bnb_4bit_supported.cache_clear()
    if not runtime.cpu_bnb_4bit_supported():
        pytest.skip("bitsandbytes NF4 does not run on this CPU")
    runtime.cpu_bnb_4bit_supported.cache_clear()
    yield
    runtime.cpu_bnb_4bit_supported.cache_clear()


def _nf4_count(model):
    import bitsandbytes as bnb
    return sum(isinstance(m, bnb.nn.Linear4bit) for m in model.modules())


@pytest.mark.parametrize("context", ["no_grad", "inference_mode"])
def test_first_load_without_grad_keeps_nf4_for_later_loads(context):
    from unsloth_zoo.cpu.loader import FastCPUModel

    with getattr(torch, context)():
        first, _ = FastCPUModel.from_pretrained(tiny_snapshot(), load_in_4bit = True)
        assert not torch.is_grad_enabled(), "the load turned grad mode back on"
    later, _ = FastCPUModel.from_pretrained(tiny_snapshot(), load_in_4bit = True)
    counts = (_nf4_count(first), _nf4_count(later))
    assert counts[0] > 0 and counts[1] > 0, f"NF4 layers (first load under {context}, later load): {counts}"


def test_first_seeded_load_initialises_the_new_head_like_later_ones():
    from unsloth_zoo.cpu.loader import FastCPUModel

    heads, states = [], []
    for _ in range(2):
        torch.manual_seed(267)
        model, _ = FastCPUModel.from_pretrained(tiny_snapshot(), load_in_4bit = True, num_labels = 1)
        heads.append(model.score.weight.detach().float().clone())
        states.append(torch.random.get_rng_state())
    gap = float((heads[0] - heads[1]).abs().max())
    assert gap == 0, f"seeded score head differs between the first and the second load by {gap}"
    assert torch.equal(states[0], states[1]), "the first load consumed extra CPU RNG draws"


def test_probe_leaves_rng_and_grad_mode_alone():
    from unsloth_zoo.cpu import runtime

    torch.manual_seed(5)
    state = torch.random.get_rng_state()
    with torch.no_grad():
        supported = runtime.cpu_bnb_4bit_supported()
        assert not torch.is_grad_enabled()
    assert supported, "probe reported NF4 unsupported when first called under torch.no_grad()"
    assert torch.equal(torch.random.get_rng_state(), state), "probe consumed the caller's CPU RNG draws"
