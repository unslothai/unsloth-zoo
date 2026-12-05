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

"""Qwen4 QSA: the strict-recompute probe uses torch's checkpoint even after Unsloth patches it."""
import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo.temporary_patches import qwen4_exp as zoo  # noqa: E402
from unsloth_zoo import gradient_checkpointing as gc  # noqa: E402


@pytest.mark.parametrize("which", ["offloaded", "smart"])
def test_probe_survives_unsloth_gradient_checkpointing(which):
    if which == "smart" and not torch.cuda.is_available():
        pytest.skip("smart gradient checkpointing patches need CUDA")
    if not zoo._detect_strict_recompute():
        pytest.skip("this torch's non-reentrant recompute hook is not recognised")
    patch, unpatch = {
        "offloaded": (gc.patch_unsloth_gradient_checkpointing, gc.unpatch_unsloth_gradient_checkpointing),
        "smart": (gc.patch_unsloth_smart_gradient_checkpointing, gc.unpatch_unsloth_smart_gradient_checkpointing),
    }[which]
    patch()
    try:
        # A later TEMPORARY_PATCHES pass re-runs the probe with the shim installed.
        assert zoo._detect_strict_recompute() is True
    finally:
        unpatch()
    assert zoo._STRICT_RECOMPUTE_DETECTED is True


def test_probe_stays_on_cpu_under_a_default_device(monkeypatch):
    made = []
    real = torch.ones

    def ones(*args, **kwargs):
        t = real(*args, **kwargs)
        made.append(t.device)
        return t

    monkeypatch.setattr(torch, "ones", ones)
    with torch.device("meta"):
        zoo._detect_strict_recompute()
    assert made and all(d.type == "cpu" for d in made)
