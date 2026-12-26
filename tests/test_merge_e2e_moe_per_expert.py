# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import pytest

import _merge_e2e_helpers as H


PER_EXPERT = ["qwen3_moe", "glm4_moe"]


def _skip_if_missing(family):
    if not H.family_available(family):
        pytest.skip(f"{family} unavailable in this transformers")


@pytest.mark.parametrize("family", PER_EXPERT)
def test_moe_per_expert_full(family, tmp_path):
    _skip_if_missing(family)
    try:
        n_adapted, _ = H.run_case(family, "full", str(tmp_path))
    except H.KeyResolutionError as e:
        # Expert key layout varies by transformers version.
        pytest.skip(f"{family}: expert key layout differs on this transformers "
                    f"version ({e}); covered by the fused suite / real-model sweep")
    assert n_adapted >= 4


@pytest.mark.parametrize("family", PER_EXPERT)
def test_moe_per_expert_attention_only_keeps_experts_byte_identical(family, tmp_path):
    _skip_if_missing(family)
    n_adapted, n_pass = H.run_case(family, "attn_only", str(tmp_path))
    assert n_adapted >= 1 and n_pass >= 1
