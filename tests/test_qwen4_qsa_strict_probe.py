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
    if not hasattr(torch._C._autograd, "_top_saved_tensors_default_hooks"):
        pytest.skip("this torch has no saved-tensors hook getter, so the probe never runs")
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


@pytest.mark.parametrize("recreate", [False, True])
def test_recompute_replays_its_own_checkpoints_choice(monkeypatch, recreate):
    # Every layer gets the same rotary tensor: a later layer's forward must not change an earlier layer's replay.
    if not zoo._detect_strict_recompute():
        pytest.skip("this torch's non-reentrant recompute hook is not recognised")
    from torch.utils.checkpoint import checkpoint

    free = [1 << 40]
    monkeypatch.setattr(zoo, "_free_device_bytes", lambda device: free[0])
    module = torch.nn.Module()
    cos = torch.ones(1, 8, 4)
    seen = []

    def block(h, anchor):
        if recreate:
            anchor = anchor.clone()
        exceeds = zoo._dense_exceeds_free_bytes(module, torch.device("cpu"), 1, 8, 1024, anchor = anchor)
        seen.append((zoo._in_backward(), exceeds))
        return (h * 2).sin() if exceeds else h.cos()

    x = torch.ones(1, 8, 4, requires_grad = True)
    first = checkpoint(block, x, cos, use_reentrant = False)
    free[0] = 1
    second = checkpoint(block, x, cos, use_reentrant = False)
    free[0] = 1 << 40
    first.sum().backward()
    second.sum().backward()
    forward = [e for b, e in seen if not b]
    replay = [e for b, e in seen if b]
    assert forward == [False, True] and replay == [False, True]
