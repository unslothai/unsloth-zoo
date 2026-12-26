# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os
import types

import torch

from unsloth_zoo.temporary_patches import moe_utils as M


def test_imports_this_tree():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(M.__file__).startswith(here)


def _mixed_host(monkeypatch, home):
    monkeypatch.setattr(M, "_grouped_mm_home", lambda: home)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def index(device):
        if device is None:
            return 0
        return device if isinstance(device, int) else device.index

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: (8, 0) if index(device) == 1 else (7, 5))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device = None: types.SimpleNamespace(gcnArchName = "gfx1151" if index(device) == 1 else "gfx1100"),
    )


def test_triton_beats_loop_on_the_home_card(monkeypatch):
    monkeypatch.setattr(M, "is_rocm_torch", lambda t: False)
    _mixed_host(monkeypatch, torch.device("cuda", 1))
    assert M._unsloth_triton_beats_loop() is True
    # No home yet: falls back to the current card.
    _mixed_host(monkeypatch, None)
    assert M._unsloth_triton_beats_loop() is False


def test_rocm_arch_preference_on_the_home_card(monkeypatch):
    monkeypatch.setattr(M, "is_rocm_torch", lambda t: True)
    _mixed_host(monkeypatch, torch.device("cuda", 1))
    assert M._rocm_arch_prefers_unsloth_triton() is True
    _mixed_host(monkeypatch, None)
    assert M._rocm_arch_prefers_unsloth_triton() is False
