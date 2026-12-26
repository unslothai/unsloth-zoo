# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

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
        pytest.skip(reason = "bitsandbytes NF4 forward/backward does not run on this CPU, nothing to isolate")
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
