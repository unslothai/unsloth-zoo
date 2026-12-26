# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import torch
import torch.utils.checkpoint as C

from unsloth_zoo.temporary_patches.utils import _in_non_reentrant_checkpoint


class _UnslothShapedCheckpointer(torch.autograd.Function):

    @staticmethod
    def forward(ctx, forward_function, hidden_states):
        with torch.no_grad():
            output = forward_function(hidden_states)
        ctx.save_for_backward(hidden_states)
        ctx.forward_function = forward_function
        ctx.probed = _in_non_reentrant_checkpoint()
        _RESULTS["unsloth"] = ctx.probed
        return output

    @staticmethod
    def backward(ctx, grad_output):
        (hidden_states,) = ctx.saved_tensors
        hidden_states = hidden_states.detach().requires_grad_(True)
        with torch.enable_grad():
            output = ctx.forward_function(hidden_states)
        torch.autograd.backward(output, grad_output)
        return None, hidden_states.grad


_RESULTS = {}


def _probe_inside(use_reentrant):
    seen = {}

    def inner(t):
        seen["answer"] = _in_non_reentrant_checkpoint()
        return t * 2

    x = torch.randn(4, 4, requires_grad = True)
    C.checkpoint(inner, x, use_reentrant = use_reentrant)
    return seen["answer"]


def test_unsloth_checkpointing_is_not_a_deferring_region():
    _RESULTS.clear()
    x = torch.randn(4, 4, requires_grad = True)
    _UnslothShapedCheckpointer.apply(lambda t: t * 2, x)
    assert _RESULTS["unsloth"] is False


def test_gradient_checkpointing_true_is_a_deferring_region():
    assert _probe_inside(use_reentrant = False) is True


def test_reentrant_checkpointing_is_not_a_deferring_region():
    assert _probe_inside(use_reentrant = True) is False


def test_gradient_checkpointing_false_is_not_a_deferring_region():
    assert _in_non_reentrant_checkpoint() is False


def test_the_unsloth_checkpointer_still_re_derives():
    """Exempt only while its backward recomputes a fresh graph."""
    import inspect

    from unsloth_zoo.gradient_checkpointing import (
        Unsloth_Offloaded_Gradient_Checkpointer as Checkpointer,
    )

    backward = inspect.getsource(Checkpointer.backward)
    assert "torch.enable_grad()" in backward, "no longer recomputes under grad"
    assert "torch.autograd.backward(" in backward, "no longer re-derives"
    assert "saved_tensors_hooks" not in backward, "now packs, so it can be stranded"


def test_the_three_accepted_values_are_still_the_three_we_cover():
    """training_utils accepts these values; a fourth needs its own answer here."""
    import inspect

    from unsloth_zoo import training_utils

    source = inspect.getsource(training_utils.prepare_model_for_training)
    assert 'use_gradient_checkpointing in (True, False, "unsloth",)' in source, (
        "the accepted set moved; this file pins an answer for each value"
    )
