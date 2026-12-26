# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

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
    assert verdict is None, verdict
    assert packed == []


def test_first_call_probe_inside_nonreentrant_checkpoint(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_MM_PROBE", "1")
    cache = []
    w = torch.randn(16, 16, requires_grad = True)

    def layer(x):
        if not cache:
            cache.append(mu._grouped_mm_trains_on(CPU))
        return torch.tanh(x @ w)

    x = torch.randn(4, 16, requires_grad = True)
    y = checkpoint.checkpoint(layer, x, use_reentrant = False)
    y.sum().backward()
    assert cache == [None]
    ref_w = w.detach().clone().requires_grad_()
    torch.tanh(x.detach() @ ref_w).sum().backward()
    assert torch.equal(w.grad, ref_w.grad)


def test_probe_runs_where_saved_tensor_hooks_are_disabled(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_GROUPED_MM_PROBE", "1")
    with torch.autograd.graph.disable_saved_tensors_hooks("functorch-style region"):
        assert mu._grouped_mm_trains_on(CPU) is None
