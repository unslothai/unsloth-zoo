# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""A bf16 or fp16 base must not be copied to MPS with a non-blocking cast during the LoRA merge."""

from __future__ import annotations

from unittest import mock

import pytest
import torch

from unsloth_zoo import saving_utils
from unsloth_zoo.saving_utils import LoraStats, _merge_lora, _merge_non_blocking

_HAS_MPS = hasattr(torch.backends, "mps") and torch.backends.mps.is_available()


@pytest.mark.parametrize("device, expected", [("mps", False), ("cuda", True), ("xpu", True), ("cpu", True)])
def test_merge_copies_are_blocking_only_on_mps(device, expected):
    with mock.patch.object(saving_utils, "_active_merge_device", return_value = device):
        assert _merge_non_blocking() is expected


@pytest.mark.skipif(not _HAS_MPS, reason = "needs an Apple GPU")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_merge_lora_keeps_the_base_on_mps(dtype):
    torch.manual_seed(0)
    r, alpha = 4, 2.0
    for _ in range(10):
        W = torch.randn(32, 32).to(dtype)
        A, B = torch.randn(r, 32), torch.randn(32, r)
        stats = LoraStats(module = None, lora_A = A, lora_B = B, alpha = alpha)
        got = _merge_lora(W.clone(), stats, "q_proj").cpu()
        want = W.float() + alpha * (B @ A)
        assert torch.allclose(got, want, atol = 1e-4, rtol = 1e-4), (got - want).abs().max().item()
