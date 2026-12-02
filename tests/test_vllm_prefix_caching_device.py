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


"""An explicit enable_prefix_caching = False survives on ROCm and XPU; CUDA below sm75 still turns it off. CPU only."""

import inspect
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
import torch

from unsloth_zoo import vllm_utils


def _caps(monkeypatch, cap):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: cap)
    monkeypatch.setattr(vllm_utils, "get_target_device", lambda *a, **k: 0, raising = False)


@pytest.mark.parametrize("device", ["hip", "xpu"])
@pytest.mark.parametrize("asked", [False, True, None])
def test_rocm_and_xpu_keep_the_callers_choice(monkeypatch, device, asked):
    monkeypatch.setattr(vllm_utils, "DEVICE_TYPE", device)
    _caps(monkeypatch, (9, 0))
    assert vllm_utils._vllm_prefix_caching(asked) is asked


@pytest.mark.parametrize("cap, asked, want", [
    ((7, 0), True, False),   # V100: prefix caching fails
    ((7, 0), False, False),
    ((7, 0), None, False),   # None would fall to vLLM's default (on)
    ((9, 0), None, None),
    ((7, 5), True, True),
    ((9, 0), False, False),  # an explicit False is kept
    ((9, 0), True, True),
])
def test_cuda_turns_it_off_only_below_sm75(monkeypatch, cap, asked, want):
    monkeypatch.setattr(vllm_utils, "DEVICE_TYPE", "cuda")
    _caps(monkeypatch, cap)
    assert vllm_utils._vllm_prefix_caching(asked) is want


def test_load_vllm_uses_the_helper():
    source = inspect.getsource(vllm_utils.load_vllm)
    assert "enable_prefix_caching = _vllm_prefix_caching(enable_prefix_caching)" in source
    assert "enable_prefix_caching = True" not in source
