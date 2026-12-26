# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Shard headers only raise the expert count, since shards may hold some experts."""

from __future__ import annotations

import types

from unsloth_zoo.saving_utils import _resolve_moe_num_experts_with_header


PREFIX = "model.layers.0.feed_forward.experts"
SCHEME = ("w1", "w3", "w2")


def _header(prefix, indices, scheme=SCHEME):
    keys = {}
    for i in indices:
        for name in scheme:
            keys[f"{prefix}.{i}.{name}.weight"] = object()
    return keys


class _Stats:
    def __init__(self, module=None, lora_A=None, lora_B=None, rank=None):
        self.module = module
        self.lora_A = lora_A
        self.lora_B = lora_B
        self.rank = rank


def test_partial_low_index_shard_does_not_lower_module_count():
    module = types.SimpleNamespace(num_experts=64)
    stats = _Stats(module=module)
    moe_num_experts = {}
    header = _header(PREFIX, range(16))

    n = _resolve_moe_num_experts_with_header(
        PREFIX, stats, moe_num_experts, header, SCHEME,
    )
    assert n == 64, f"shard-local 16 must not override module 64 (got {n})"
    assert moe_num_experts[PREFIX] == 64


def test_header_seeds_count_when_module_absent_single_shard():
    stats = _Stats(module=None)
    moe_num_experts = {}
    header = _header(PREFIX, range(64))

    n = _resolve_moe_num_experts_with_header(
        PREFIX, stats, moe_num_experts, header, SCHEME,
    )
    assert n == 64, f"header must seed the count when nothing else resolves (got {n})"
    assert moe_num_experts[PREFIX] == 64


def test_header_raises_a_degenerate_derived_count():
    import torch

    stats = _Stats(
        module=None,
        lora_A=torch.zeros((8, 16)),   # total_rank == rank -> derived count 1
        lora_B=torch.zeros((16, 8)),
        rank=8,
    )
    moe_num_experts = {}
    header = _header(PREFIX, range(64))

    n = _resolve_moe_num_experts_with_header(
        PREFIX, stats, moe_num_experts, header, SCHEME,
    )
    assert n == 64, f"header must raise a degenerate derived count of 1 (got {n})"


def test_fused_lora_shape_count_not_lowered_by_partial_shard():
    import torch

    stats = _Stats(
        module=None,
        lora_A=torch.zeros((64 * 8, 16)),
        lora_B=torch.zeros((16, 64 * 8)),
        rank=8,
    )
    moe_num_experts = {}
    header = _header(PREFIX, range(16))

    n = _resolve_moe_num_experts_with_header(
        PREFIX, stats, moe_num_experts, header, SCHEME,
    )
    assert n == 64, f"fused-LoRA count 64 must survive a partial 16-expert shard (got {n})"


def test_no_per_expert_tensors_returns_none():
    stats = _Stats(module=None)
    moe_num_experts = {}
    header = {"model.layers.0.self_attn.q_proj.weight": object()}

    n = _resolve_moe_num_experts_with_header(
        PREFIX, stats, moe_num_experts, header, SCHEME,
    )
    assert n is None
