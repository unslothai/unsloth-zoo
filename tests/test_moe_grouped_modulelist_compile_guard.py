# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A traced CALLS increment recompiles each call"""
import pytest
import torch

from unsloth_zoo.temporary_patches import moe_grouped_modulelist as ML

import test_moe_grouped_modulelist_lora as lora_helpers  # noqa: E402

pytestmark = lora_helpers.pytestmark


def test_compiled_grouped_forward_does_not_recompile_per_call():
    from torch._dynamo.testing import CompileCounter

    model, blk = lora_helpers.build("qwen3", prefer_hf = False, targets = "all")
    lora_helpers.enable(model, blk)
    x = torch.randn(2, 16, lora_helpers.H, device = lora_helpers.DEV, dtype = lora_helpers.DT)

    before = dict(ML.CALLS)
    with torch.no_grad():
        want = blk(x)
    assert ML.CALLS["grouped"] == before["grouped"] + 1

    torch._dynamo.reset()
    counter = CompileCounter()
    compiled = torch.compile(blk.forward, backend = counter, dynamic = False)
    with torch.no_grad():
        outs = [compiled(x)]
        first = counter.frame_count
        outs += [compiled(x) for _ in range(3)]
    torch._dynamo.reset()
    assert first >= 1
    assert counter.frame_count == first, f"{counter.frame_count - first} recompiles in 3 repeat calls"
    for out in outs:
        got = out[0] if isinstance(out, tuple) else out
        ref = want[0] if isinstance(want, tuple) else want
        torch.testing.assert_close(got, ref)
