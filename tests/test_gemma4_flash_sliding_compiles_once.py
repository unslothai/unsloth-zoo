# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""A compiled Gemma 4 sliding layer without a mask is built once, with no graph break, and still takes the fast path."""

import pytest
import torch
from torch._dynamo.testing import CompileCounterWithBackend

from unsloth_zoo.temporary_patches import gemma4_flash_sliding as gf


class Gemma4SlidingFake(torch.nn.Module):
    is_sliding = is_causal = True
    num_key_value_groups = 1

    def __init__(self, window):
        super().__init__()
        self.sliding_window = window

    def forward(self, x):
        return gf._sdpa_maybe_flash_sliding(self, x, x, x, None, scaling = 1.0)[0] * 2


@pytest.fixture(params = [(32, "_CAUSAL_ENGAGED"), (4, "_BANDED_ENGAGED")], ids = ["causal", "banded"])
def layers(request, monkeypatch):
    def not_taken(*args, **kwargs):
        raise AssertionError("the fast path was not taken")

    monkeypatch.setenv("UNSLOTH_BANDED_SDPA", "1")
    monkeypatch.delenv("UNSLOTH_GEMMA4_FLASH_SLIDING", raising = False)
    monkeypatch.setattr(gf, "_ORIG_SDPA", [not_taken])
    window, name = request.param
    monkeypatch.setattr(gf, name, [0])
    gf._enabled.cache_clear()
    gf._force_banded.cache_clear()
    torch._dynamo.reset()
    yield [Gemma4SlidingFake(window) for _ in range(3)], getattr(gf, name)
    torch._dynamo.reset()
    gf._enabled.cache_clear()
    gf._force_banded.cache_clear()


def test_a_chain_of_compiled_layers_is_built_once(layers):
    chain, engaged = layers
    counter = CompileCounterWithBackend("eager")

    @torch.compile(backend = counter, fullgraph = True)
    def run(x):
        return [layer(x) for layer in chain]

    x = torch.randn(1, 2, 16, 8)
    want = [layer(x) for layer in chain]
    assert engaged == [len(chain)]
    for _ in range(4):
        assert all(map(torch.equal, run(x), want))
        chain[0](x)   # eager calls move the count between compiled ones
    assert counter.frame_count == 1
