# SPDX-License-Identifier: AGPL-3.0-only

import os

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")

from unsloth_zoo.gradient_checkpointing import (
    Unsloth_Gradient_Checkpointer,
    in_gradient_checkpoint_recompute,
    _gradient_checkpoint_recompute_marker,
)
import unsloth_zoo.temporary_patches.moe_utils as mu


def test_marker_idempotent_nesting_and_exception_safe():
    assert in_gradient_checkpoint_recompute() is False
    with _gradient_checkpoint_recompute_marker():
        assert in_gradient_checkpoint_recompute() is True
        with _gradient_checkpoint_recompute_marker():
            assert in_gradient_checkpoint_recompute() is True
        assert in_gradient_checkpoint_recompute() is True
    assert in_gradient_checkpoint_recompute() is False

    with pytest.raises(ValueError):
        with _gradient_checkpoint_recompute_marker():
            assert in_gradient_checkpoint_recompute() is True
            raise ValueError("boom")
    assert in_gradient_checkpoint_recompute() is False


def test_marker_true_only_during_gc_recompute():
    seen = []

    def fn(x, *args):
        seen.append(in_gradient_checkpoint_recompute())
        return (x * 2,)

    x = torch.randn(4, requires_grad=True)
    (out,) = Unsloth_Gradient_Checkpointer.apply(fn, x)
    assert seen == [False], seen
    out.sum().backward()
    assert seen == [False, True], seen
    assert in_gradient_checkpoint_recompute() is False
    assert torch.allclose(x.grad, torch.full_like(x, 2.0))


def test_recompute_policy_adaptive_and_overrides(monkeypatch):
    # The real _base_is_recomputable guard needs CUDA and torch._grouped_mm.
    monkeypatch.setattr(mu, "_base_is_recomputable", lambda src: True)
    src = object()

    monkeypatch.delenv("UNSLOTH_MOE_RECOMPUTE", raising=False)
    assert mu._moe_recompute_enabled(src) is True
    with _gradient_checkpoint_recompute_marker():
        assert mu._moe_recompute_enabled(src) is False

    monkeypatch.setenv("UNSLOTH_MOE_RECOMPUTE", "1")
    with _gradient_checkpoint_recompute_marker():
        assert mu._moe_recompute_enabled(src) is True

    monkeypatch.setenv("UNSLOTH_MOE_RECOMPUTE", "0")
    assert mu._moe_recompute_enabled(src) is False

    monkeypatch.delenv("UNSLOTH_MOE_RECOMPUTE", raising=False)
    monkeypatch.setattr(mu, "_base_is_recomputable", lambda src: False)
    assert mu._moe_recompute_enabled(src) is False
