# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
from _sequence_tiling_models import GatedMLP, H  # noqa: E402
from unsloth_zoo.gradient_checkpointing import unsloth_gradient_checkpoint  # noqa: E402


def test_user_compile_around_unsloth_gradient_checkpoint_breaks_once():
    from torch._dynamo.testing import CompileCounterWithBackend
    from torch._dynamo.utils import counters
    m = GatedMLP()

    def f(x):
        h = x * 2
        return unsloth_gradient_checkpoint(m, h) + 1

    torch._dynamo.reset()
    counters.clear()
    cnt = CompileCounterWithBackend("aot_eager")
    x = torch.randn(2, 8, H, requires_grad = True)
    y = torch.compile(f, backend = cnt)(x)
    y.sum().backward()
    breaks = sum(counters["graph_break"].values())
    assert breaks <= 1, dict(counters["graph_break"])
    xr = x.detach().clone().requires_grad_()
    torch.testing.assert_close(y, f(xr))
