# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import torch
import torch.nn as nn

from unsloth_zoo.temporary_patches import moe_ready_epoch
from unsloth_zoo.temporary_patches import gpt_oss_grouped_qlora as gq


def _experts(marked):
    experts = nn.Module()
    experts.gate_up_projs = nn.ModuleList([nn.Linear(4, 8, bias = False) for _ in range(2)])
    if marked:
        for lin in experts.gate_up_projs:
            lin.weight._unsloth_fsdp2_gathered = True
    return experts


def test_fsdp2_gathered_subtree_gets_no_cached_record():
    assert moe_ready_epoch.FSDP2_GATHERED == "_unsloth_fsdp2_gathered"
    hooked, _ = moe_ready_epoch.scan(_experts(marked = True))
    assert hooked
    hooked, _ = moe_ready_epoch.scan(_experts(marked = False))
    assert not hooked


def test_stack_provider_rereads_its_table_when_refreshing(monkeypatch):
    seen = []
    monkeypatch.setattr(gq, "nf4_dequant_expert_stack", lambda tb, dtype: seen.append(tb["id"]) or torch.zeros(1, 2, 3))
    stale, fresh = {"id": "forward", "dtype": torch.bfloat16}, {"id": "backward", "dtype": torch.bfloat16}
    provider = gq._StackProvider(stale, torch.bfloat16, lambda: None, lambda: fresh)
    assert provider().shape == (1, 3, 2)
    assert seen == ["backward"]
    seen.clear()
    gq._StackProvider(stale, torch.bfloat16, lambda: None)()
    assert seen == ["forward"]
