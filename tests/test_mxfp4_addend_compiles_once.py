# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""A compiled layer that adds a LoRA to packed MXFP4 experts is built once, not at every step."""

import torch
from torch._dynamo.testing import CompileCounterWithBackend

from unsloth_zoo import mxfp4_gemm


def test_the_launch_count_is_no_guard():
    torch._dynamo.reset()
    counter = CompileCounterWithBackend("eager")

    @torch.compile(backend = counter)
    def add(x):
        return mxfp4_gemm._addend_for(x, (4, 8)) * 2

    x = torch.ones(4, 8)
    for _ in range(5):
        assert torch.equal(add(x), x * 2)
    assert counter.frame_count == 1


def test_eager_calls_are_still_counted():
    before = mxfp4_gemm.ADDEND_STATS["launches"]
    mxfp4_gemm._addend_for(torch.ones(4, 8), (4, 8))
    assert mxfp4_gemm.ADDEND_STATS["launches"] == before + 1
