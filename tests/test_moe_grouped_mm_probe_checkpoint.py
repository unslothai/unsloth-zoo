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

"""The grouped_mm training probe runs lazily, possibly inside the first checkpointed experts call. Its saved tensors
must stay out of the caller's saved-tensor hooks: torch's non-reentrant checkpoint counted them in the forward but not
in the recompute (verdict cached by then) and raised CheckpointError. CPU only."""

import pytest
import torch
import torch.utils.checkpoint as checkpoint

from unsloth_zoo.temporary_patches import moe_utils as mu

CPU = torch.device("cpu")


def _cpu_grouped_mm_trains():
    try:
        return hasattr(torch, "_grouped_mm") and mu._grouped_mm_trains_on(CPU) is None
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _cpu_grouped_mm_trains(), reason = "torch._grouped_mm does not train on CPU here")


def test_probe_saves_nothing_into_outer_hooks(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_MM_PROBE", "1")
    packed = []

    def pack(t):
        packed.append(tuple(t.shape))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        verdict = mu._grouped_mm_trains_on(CPU)
    assert verdict is None, verdict  # the probe really ran its fwd + dX + dW
    assert packed == []


def test_first_call_probe_inside_nonreentrant_checkpoint(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_MM_PROBE", "1")
    cache = []
    w = torch.randn(16, 16, requires_grad = True)

    def layer(x):
        if not cache:  # lazy probe, cached after the first pass as _probe_torch_grouped_mm_supported does
            cache.append(mu._grouped_mm_trains_on(CPU))
        return torch.tanh(x @ w)

    x = torch.randn(4, 16, requires_grad = True)
    y = checkpoint.checkpoint(layer, x, use_reentrant = False)
    y.sum().backward()  # CheckpointError on the base: 3 more tensors saved in the forward than in the recompute
    assert cache == [None]
    ref_w = w.detach().clone().requires_grad_()
    torch.tanh(x.detach() @ ref_w).sum().backward()
    assert torch.equal(w.grad, ref_w.grad)


def test_probe_runs_where_saved_tensor_hooks_are_disabled(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_MM_PROBE", "1")
    with torch.autograd.graph.disable_saved_tensors_hooks("functorch-style region"):
        assert mu._grouped_mm_trains_on(CPU) is None
