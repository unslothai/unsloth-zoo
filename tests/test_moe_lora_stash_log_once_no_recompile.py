# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Gating on the log key recompiles."""

import torch

import unsloth_zoo.temporary_patches.moe_utils as mu


class _Experts(torch.nn.Module):
    pass


def test_logging_the_unread_stash_does_not_recompile_the_caller(monkeypatch):
    from torch._dynamo.testing import CompileCounter

    monkeypatch.setattr(mu, "_MOE_LORA_STASH_UNREAD_LOGGED", set())
    experts = _Experts()

    def forward(x):
        mu._log_moe_lora_stash_unread_once(experts, "down_proj")
        return x * 2

    counter = CompileCounter()
    compiled = torch.compile(forward, backend = counter, fullgraph = True)
    torch._dynamo.reset()
    try:
        for _ in range(3):
            compiled(torch.ones(4))
    finally:
        torch._dynamo.reset()
    assert counter.frame_count == 1, counter.frame_count
