# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import os

import pytest
import torch


def _unused_fast_ce(*args, **kwargs):
    raise AssertionError("the custom ignore_index path must not reach the -100 kernel")


@pytest.fixture
def patched_loss():
    lu = pytest.importorskip("transformers.loss.loss_utils")
    from unsloth_zoo import loss_utils as zoo_loss
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.abspath(zoo_loss.__file__).startswith(here)
    saved = dict(lu.LOSS_MAPPING)
    try:
        zoo_loss.patch_loss_functions(_unused_fast_ce, torch_compile = False)
        yield lu.LOSS_MAPPING["ForCausalLM"]
    finally:
        lu.LOSS_MAPPING.clear()
        lu.LOSS_MAPPING.update(saved)


@pytest.mark.parametrize("n_items", [torch.tensor(0), 0], ids = ["tensor", "int"])
def test_all_ignored_window_gives_zero_loss_and_grad(patched_loss, n_items):
    logits = torch.randn(2, 6, 11, requires_grad = True)
    labels = torch.full((2, 6), -1)
    loss = patched_loss(logits, labels, 11, num_items_in_batch = n_items, ignore_index = -1)
    assert torch.isfinite(loss) and loss.item() == 0.0, loss
    loss.backward()
    assert torch.isfinite(logits.grad).all() and not logits.grad.any()


def test_nonzero_items_are_unchanged(patched_loss):
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 6, 11, generator = g)
    labels = torch.randint(0, 11, (2, 6), generator = g)
    labels[0, :3] = -1
    n = torch.tensor(5)
    got = patched_loss(logits, labels, 11, num_items_in_batch = n, ignore_index = -1)
    shift_logits = logits[:, :-1].reshape(-1, 11).float()
    shift_labels = labels[:, 1:].reshape(-1)
    expected = torch.nn.functional.cross_entropy(shift_logits, shift_labels, ignore_index = -1, reduction = "sum") / n
    torch.testing.assert_close(got, expected)
