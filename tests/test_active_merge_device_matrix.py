# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import sys
import types
from dataclasses import dataclass
from typing import Optional
from unittest import mock

import pytest
import torch


@dataclass
class AcceleratorProfile:
    name: str
    cuda_available: bool
    hip_version: Optional[str]    # torch.version.hip; None on NVIDIA
    xpu_available: bool
    mps_available: bool
    expect_device: str            # _active_merge_device() return value
    notes: str = ""


PROFILES = [
    AcceleratorProfile(
        name="nvidia_cuda",
        cuda_available=True, hip_version=None,
        xpu_available=False, mps_available=False,
        expect_device="cuda",
    ),
    AcceleratorProfile(
        name="amd_rocm",
        cuda_available=True, hip_version="6.1",
        xpu_available=False, mps_available=False,
        expect_device="cuda",
        notes="PyTorch ROCm aliases torch.cuda.* over HIP, so the cuda "
              "branch correctly covers AMD without a separate code path.",
    ),
    AcceleratorProfile(
        name="intel_xpu",
        cuda_available=False, hip_version=None,
        xpu_available=True, mps_available=False,
        expect_device="xpu",
    ),
    AcceleratorProfile(
        name="apple_silicon_mps",
        cuda_available=False, hip_version=None,
        xpu_available=False, mps_available=True,
        expect_device="mps",
        notes="MPS is the on-host LoRA merge device for the MLX backend; "
              "previously dropped when the helper routed through "
              "DEVICE_TYPE_TORCH (cuda/xpu/hip only).",
    ),
    AcceleratorProfile(
        name="cpu_only",
        cuda_available=False, hip_version=None,
        xpu_available=False, mps_available=False,
        expect_device="cpu",
    ),
]

PROFILE_IDS = [p.name for p in PROFILES]


@pytest.fixture
def spoof_accelerator(monkeypatch):
    """Clear the _active_merge_device lru_cache around each test so no stale answer leaks."""
    from unsloth_zoo.saving_utils import _active_merge_device

    _active_merge_device.cache_clear()

    def _apply(profile: AcceleratorProfile):
        monkeypatch.setattr(torch.cuda, "is_available", lambda: profile.cuda_available)

        torch_version = torch.version
        monkeypatch.setattr(torch_version, "hip", profile.hip_version, raising=False)

        if hasattr(torch, "xpu"):
            monkeypatch.setattr(torch.xpu, "is_available", lambda: profile.xpu_available)
        elif profile.xpu_available:
            xpu_stub = types.SimpleNamespace(is_available=lambda: True)
            monkeypatch.setattr(torch, "xpu", xpu_stub, raising=False)

        if hasattr(torch.backends, "mps"):
            monkeypatch.setattr(torch.backends.mps, "is_available",
                                lambda: profile.mps_available)
        elif profile.mps_available:
            mps_stub = types.SimpleNamespace(is_available=lambda: True)
            monkeypatch.setattr(torch.backends, "mps", mps_stub, raising=False)

        _active_merge_device.cache_clear()

    yield _apply

    _active_merge_device.cache_clear()


@pytest.mark.parametrize("profile", PROFILES, ids=PROFILE_IDS)
def test_active_merge_device_cascade(profile, spoof_accelerator):
    from unsloth_zoo.saving_utils import _active_merge_device
    spoof_accelerator(profile)
    actual = _active_merge_device()
    assert actual == profile.expect_device, (
        f"profile {profile.name}: expected {profile.expect_device!r}, "
        f"got {actual!r}. {profile.notes}"
    )


def test_active_merge_device_takes_no_args(spoof_accelerator):
    """The pre-fix _active_merge_device(W) silently dropped MPS, so it takes no args."""
    from unsloth_zoo.saving_utils import _active_merge_device
    spoof_accelerator(PROFILES[0])
    _active_merge_device()


def test_cuda_takes_priority_over_xpu_mps(spoof_accelerator):
    from unsloth_zoo.saving_utils import _active_merge_device
    profile = AcceleratorProfile(
        name="cuda_plus_xpu_plus_mps",
        cuda_available=True, hip_version=None,
        xpu_available=True, mps_available=True,
        expect_device="cuda",
    )
    spoof_accelerator(profile)
    assert _active_merge_device() == "cuda"


def test_xpu_takes_priority_over_mps(spoof_accelerator):
    from unsloth_zoo.saving_utils import _active_merge_device
    profile = AcceleratorProfile(
        name="xpu_plus_mps",
        cuda_available=False, hip_version=None,
        xpu_available=True, mps_available=True,
        expect_device="xpu",
    )
    spoof_accelerator(profile)
    assert _active_merge_device() == "xpu"


def test_lru_cache_freezes_first_result(spoof_accelerator):
    from unsloth_zoo.saving_utils import _active_merge_device

    spoof_accelerator(PROFILES[0])
    first = _active_merge_device()
    assert first == "cuda"

    with mock.patch.object(torch.cuda, "is_available", return_value=False):
        cached = _active_merge_device()
        assert cached == "cuda", "lru_cache should freeze the first result"

    _active_merge_device.cache_clear()
    with mock.patch.object(torch.cuda, "is_available", return_value=False), \
         mock.patch.object(torch.backends.mps, "is_available", return_value=True):
        if hasattr(torch, "xpu"):
            with mock.patch.object(torch.xpu, "is_available", return_value=False):
                fresh = _active_merge_device()
        else:
            fresh = _active_merge_device()
        assert fresh == "mps"
