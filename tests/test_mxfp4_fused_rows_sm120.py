# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Auto cutoff for the fused MXFP4 expert GEMM: 768 rows per expert on sm_120, 192 elsewhere (no GPU needed)."""

import types

import pytest
import torch

import unsloth_zoo.mxfp4_gemm as mg
import unsloth_zoo.temporary_patches.moe_utils as mu

E = 32


@pytest.fixture
def arch(monkeypatch):
    def make(capability, rocm = False):
        monkeypatch.setattr(mg, "mxfp4_grouped_mm_available", lambda device = None: True)
        monkeypatch.setattr(mu, "_triton_grouped_mm_capability", lambda index: tuple(capability))
        monkeypatch.setattr(mu, "is_rocm_torch", lambda torch_module = None: rocm)
        monkeypatch.delenv("UNSLOTH_MXFP4_FUSED_GEMM", raising = False)
        monkeypatch.delenv("UNSLOTH_MXFP4_FUSED_MAX_ROWS", raising = False)
        return types.SimpleNamespace(device = torch.device("cuda", 0), shape = (E, 64, 2, 16))
    return make


def fused(param, rows_per_expert):
    return mu._mxfp4_fused_enabled(param, torch.bfloat16, rows_per_expert * E)


@pytest.mark.parametrize("rows", [1, 128, 191, 192, 256, 512, 767])
def test_sm120_fuses_below_768(arch, rows):
    assert fused(arch((12, 0)), rows)


@pytest.mark.parametrize("rows", [768, 1024, 4096])
def test_sm120_dequantizes_from_768(arch, rows):
    assert not fused(arch((12, 0)), rows)


@pytest.mark.parametrize("capability", [(8, 0), (8, 9), (9, 0), (10, 0), (12, 1)])
def test_other_archs_keep_192(arch, capability):
    param = arch(capability)
    assert fused(param, 191)
    assert not fused(param, 192)
    assert not fused(param, 512)


def test_rocm_keeps_192(arch):
    param = arch((12, 0), rocm = True)
    assert fused(param, 191)
    assert not fused(param, 256)


def test_env_cutoff_overrides_default(arch, monkeypatch):
    param = arch((12, 0))
    monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_MAX_ROWS", "100")
    assert fused(param, 99)
    assert not fused(param, 256)
    param = arch((10, 0))
    monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_MAX_ROWS", "1024")
    assert fused(param, 512)


def test_kill_switches(arch, monkeypatch):
    param = arch((12, 0))
    for mode in ("0", "dequant"):
        monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_GEMM", mode)
        assert not fused(param, 256)
    monkeypatch.setenv("UNSLOTH_MXFP4_FUSED_GEMM", "1")
    assert fused(param, 4096)


def test_default_table():
    assert mu._mxfp4_default_max_rows((12, 0)) == 768
    for capability in ((8, 0), (9, 0), (10, 0), (12, 1)):
        assert mu._mxfp4_default_max_rows(capability) == 192
