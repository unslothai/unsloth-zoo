# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The one-read-per-tile loss kernel runs only on cards where it was measured faster."""

import pytest
import torch

import unsloth_zoo.fused_losses.fused_linear as fl


@pytest.mark.parametrize("capability,on", [
    ((7, 5), False),   # T4: up to 13% slower
    ((8, 0), False),   # A100: not measured
    ((8, 6), True),    # RTX 30
    ((8, 9), True),    # RTX 40
    ((9, 0), False),   # H100: not measured
    ((12, 0), True),   # RTX 50
])
def test_only_measured_cards_use_it(monkeypatch, capability, on):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device = None: capability)
    monkeypatch.setattr(fl, "_IS_HIP", False)
    fl._flash_tile_card.cache_clear()
    try:
        assert fl._flash_tile_card(torch.device("cuda", 0)) is on
        assert fl._flash_tile_card(torch.device("cpu")) is False
        fl._flash_tile_card.cache_clear()
        monkeypatch.setattr(fl, "_IS_HIP", True)
        assert fl._flash_tile_card(torch.device("cuda", 0)) is False
    finally:
        fl._flash_tile_card.cache_clear()
