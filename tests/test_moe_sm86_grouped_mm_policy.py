# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Regression tests for SM86 Triton grouped-MM auto-row calibration and isolated 33-64 tile bucket."""

import torch

from unsloth_zoo.temporary_patches import moe_grouped_fp16 as mg
from unsloth_zoo.temporary_patches import moe_utils as mu


def test_sm86_auto_rows_only_changes_sm86_many():
    table = mu._TRITON_GROUPED_MM_AUTO_ROWS
    # Every non-SM86 architecture stays strictly untouched.
    assert table[(8, 0)] == {"lora": -1, "many": 2048, "mid": 4096, "few": 512, "dw": 128, "dw_few": 128}
    assert table[(12, 0)] == {"lora": -1, "many": 2048, "mid": 1024, "few": 256, "dw": 256, "dw_few": 64}
    assert table[(12, 1)] == {"lora": -1, "many": 2048, "mid": 256, "few": 256, "dw": 64, "dw_few": 64}
    assert table[(8, 9)] == {"lora": -1, "many": 1024, "mid": 2048, "few": 32, "dw": 0, "dw_few": 0}
    assert table[(7, 5)] == {"lora": 128, "many": 0, "mid": 0, "few": 0, "dw": 0, "dw_few": 0}
    # SM86 keeps conservative mid=32, few=32 and dw=dw_few=0; only "many" (E >= 64 base GEMMs) raised to 1024.
    assert table[(8, 6)] == {"lora": -1, "many": 1024, "mid": 32, "few": 32, "dw": 0, "dw_few": 0}


def test_sm86_kind_classification_and_env_overrides(monkeypatch):
    assert mu._triton_grouped_mm_kind(2048, 768, 64) == "many"
    assert mu._triton_grouped_mm_kind(2048, 768, 128) == "many"
    assert mu._triton_grouped_mm_kind(2048, 768, 16) == "mid"
    assert mu._triton_grouped_mm_kind(4096, 6144, 16) == "few"
    assert mu._triton_grouped_mm_kind(2048, 16, 64) == "lora"

    monkeypatch.setattr(mu, "_GROUPED_MM_TRITON_OP", object())
    monkeypatch.setattr(mu, "_triton_grouped_mm_capability", lambda _idx: (8, 6))
    monkeypatch.setattr(mu, "is_rocm_torch", lambda _t: False)
    assert mu._triton_grouped_mm_policy(0, "many", "auto", None, None) == 1024
    assert mu._triton_grouped_mm_policy(0, "mid", "auto", None, None) == 32
    assert mu._triton_grouped_mm_policy(0, "few", "auto", None, None) == 32
    assert mu._triton_grouped_mm_policy(0, "dw", "auto", None, None) == 0
    assert mu._triton_grouped_mm_policy(0, "many", "0", None, None) == 0
    assert mu._triton_grouped_mm_policy(0, "many", "auto", "1", None) == 0
    assert mu._triton_grouped_mm_policy(0, "many", "auto", None, "256") == 256


def test_sm86_33_to_64_tile_bucket_isolated_from_sm89(monkeypatch):
    monkeypatch.setattr(mg, "is_rocm_torch", lambda _t: False)
    monkeypatch.setattr(mg, "_capability", lambda _d: (8, 6))
    monkeypatch.setattr(mg, "_smem_limit", lambda _d: 101376)
    assert mg._generic_family(torch.device("cpu")) == "sm86"
    cfg64 = mg.generic_gemm_config(64 * 64, 64, 1536, 2048, torch.device("cpu"), torch.bfloat16)
    assert cfg64[:3] == (64, 256, 64)

    monkeypatch.setattr(mg, "_capability", lambda _d: (8, 9))
    assert mg._generic_family(torch.device("cpu")) == "sm89"
    cfg89 = mg.generic_gemm_config(64 * 64, 64, 1536, 2048, torch.device("cpu"), torch.bfloat16)
    assert cfg89[:3] == (128, 128, 64)
