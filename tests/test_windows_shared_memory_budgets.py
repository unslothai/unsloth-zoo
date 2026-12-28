# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2026-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""On an RTX Spark CUDA counts 110 GiB as free, but Windows may have far less: the zoo's budgets ask Unsloth."""

import sys
import types

import pytest
import torch

from unsloth_zoo import memory_budget, saved_attention
from unsloth_zoo.temporary_patches import moe_expert_cache

GIB = 1 << 30
CARD = torch.device("cuda", 0)


@pytest.fixture
def card(monkeypatch):
    values = dict(
        is_available = lambda: True,
        mem_get_info = lambda device = None: (100 * GIB, 110 * GIB),
        memory_reserved = lambda device = None: 10 * GIB,
        memory_allocated = lambda device = None: 7 * GIB,
        max_memory_reserved = lambda device = None: 10 * GIB,
        get_per_process_memory_fraction = lambda device = None: 1.0,
    )
    for name, value in values.items():
        monkeypatch.setattr(torch.cuda, name, value, raising = False)
    monkeypatch.setattr(memory_budget, "DEVICE_TYPE", "cuda")
    monkeypatch.delitem(sys.modules, "unsloth._windows_commit", raising = False)

    def windows_has(gib):
        limit = types.ModuleType("unsloth._windows_commit")
        limit.spare_gpu_bytes = lambda free, device = None: min(free, gib * GIB)
        monkeypatch.setitem(sys.modules, "unsloth._windows_commit", limit)

    return windows_has


def _budgets():
    return dict(
        usable = memory_budget.cuda_usable_bytes() / GIB,
        target = memory_budget._default_target_gb(),
        attention = saved_attention._device_capacity(CARD) / GIB,
        experts_free = moe_expert_cache._mem(CARD)[0] / GIB,
        experts = moe_expert_cache._capacity(CARD) / GIB,
    )


def test_without_unsloth_nothing_changes(card):
    assert _budgets() == dict(usable = 100, target = 50, attention = 110, experts_free = 103, experts = 110)


def test_a_limit_above_the_free_memory_changes_nothing(card):
    before = _budgets()
    card(200)
    assert _budgets() == before


def test_the_limit_of_windows_counts(card):
    card(20)
    assert _budgets() == dict(usable = 20, target = 10, attention = 30, experts_free = 23, experts = 30)


def test_grpo_takes_smaller_batches_below_the_limit(card):
    from unsloth_zoo.rl_replacements import autotune_batch_and_chunks
    job = dict(total_input_rows = 32, seq_len = 4096, hidden_size = 2560, vocab_size = 151936)
    assert autotune_batch_and_chunks(**job)[0] == 32
    card(20)
    assert 1 <= autotune_batch_and_chunks(**job)[0] < 32
