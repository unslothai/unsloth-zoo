# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import pytest
import torch

import _merge_e2e_helpers as H


DENSE = ["llama", "qwen3", "mistral", "gemma2"]


def _skip_if_missing(family):
    if not H.family_available(family):
        pytest.skip(f"{family} unavailable in this transformers")


@pytest.mark.parametrize("family", DENSE)
@pytest.mark.parametrize("scenario", ["full", "attn_only", "mlp_only"])
def test_dense_merge(family, scenario, tmp_path):
    _skip_if_missing(family)
    n_adapted, n_pass = H.run_case(family, scenario, str(tmp_path))
    assert n_adapted >= 1 and n_pass >= 1


@pytest.mark.parametrize("family", DENSE)
def test_dense_merge_bf16(family, tmp_path):
    _skip_if_missing(family)
    H.run_case(family, "full", str(tmp_path), dtype=torch.bfloat16)


def test_dense_per_module_alpha_rank_pattern(tmp_path):
    _skip_if_missing("llama")
    H.run_case(
        "llama", "full", str(tmp_path),
        alpha_pattern={"q_proj": 4, "down_proj": 64},
        rank_pattern={"q_proj": 4, "down_proj": 16},
    )


def test_dense_forced_multishard(tmp_path):
    _skip_if_missing("llama")
    H.run_case("llama", "full", str(tmp_path), max_shard_size="40KB")
