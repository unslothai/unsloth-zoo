# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A checkpoint nested in a recompute must not offload: it would overwrite GPU_BUFFERS."""

import pytest
import torch
import torch.utils.checkpoint as torch_checkpoint

gc = pytest.importorskip("unsloth_zoo.gradient_checkpointing")

D_OUTER, D_INNER = 8, 64


@pytest.fixture
def smart_gc(monkeypatch):
    gc._capture_pristine_checkpoint_once()
    pristine = torch_checkpoint._unsloth_pristine_checkpoint
    # The outer input stays under MINIMUM_SIZE; the nested one is above it.
    state = dict(
        LAST_GC_INDEX = 0, CURRENT_GC_INDEX = 0, FIRST_PASS = False, BACKWARD_PASS = True,
        MINIMUM_SIZE = 4 * 4 * 32, CPU_BUFFERS = [], CPU_INDEX = 0, USE_DOUBLE_BUFFER = False,
    )
    for name, value in state.items():
        monkeypatch.setattr(gc, name, value, raising = False)
    offload_entries = []

    def keeps_on_device(device_index, size):
        offload_entries.append((gc.in_gradient_checkpoint_recompute(), size))
        raise AssertionError("UnslothCheckpointFunction took the offload branch")

    monkeypatch.setattr(gc, "_keeps_on_device", keeps_on_device)
    monkeypatch.setattr(torch_checkpoint, "_old_checkpoint", pristine, raising = False)
    monkeypatch.setattr(torch_checkpoint, "checkpoint", gc.unsloth_checkpoint)
    return offload_entries


def _make_layer():
    torch.manual_seed(0)
    up = torch.nn.Linear(D_OUTER, D_INNER)
    inner = torch.nn.Linear(D_INNER, D_INNER)
    down = torch.nn.Linear(D_INNER, D_OUTER)
    return up, inner, down


def _layer_forward(up, inner, down, x, nested):
    y = up(x)
    if nested:
        z = torch_checkpoint.checkpoint(lambda t: torch.nn.functional.gelu(inner(t)), y, use_reentrant = False)
    else:
        z = torch.nn.functional.gelu(inner(y))
    return x + down(z)


def _grads(modules, x):
    return [p.grad.clone() for m in modules for p in m.parameters()] + [x.grad.clone()]


def test_nested_checkpoint_during_recompute_keeps_input_on_device(smart_gc):
    up, inner, down = _make_layer()
    x0 = torch.randn(4, D_OUTER)

    x_ref = x0.clone().requires_grad_(True)
    _layer_forward(up, inner, down, x_ref, nested = False).square().sum().backward()
    want = _grads((up, inner, down), x_ref)
    for m in (up, inner, down): m.zero_grad(set_to_none = True)

    generation = gc.OFFLOAD_GENERATION
    x = x0.clone().requires_grad_(True)
    out = torch_checkpoint.checkpoint(
        lambda t: _layer_forward(up, inner, down, t, nested = True), x, use_reentrant = True,
    )
    out.square().sum().backward()

    assert smart_gc == [], f"nested checkpoint entered the offload branch: {smart_gc}"
    assert gc.OFFLOAD_GENERATION == generation
    got = _grads((up, inner, down), x)
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w, rtol = 0, atol = 0)


def test_top_level_checkpoint_still_reaches_offload_branch(smart_gc):
    x = torch.randn(4, D_INNER, requires_grad = True)
    with pytest.raises(AssertionError, match = "offload branch"):
        torch_checkpoint.checkpoint(lambda t: t * 2, x, use_reentrant = True)
    assert smart_gc == [(False, 4 * D_INNER * 4)]
