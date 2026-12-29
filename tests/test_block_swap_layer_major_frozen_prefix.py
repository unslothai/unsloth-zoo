# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch
from test_block_swap import _scheduler
from test_block_swap_layer_major import (
    _assert_same,
    _batches,
    _grads,
    _layer_major,
    _layers,
    _model,
    _standard,
    _step,
    lm,
)
from torch.nn.modules import module as nn_module

LAYERS, DEPTH, MICRO = 8, 2, 2


def _swapped(model, layers, frozen):
    for layer in layers[:frozen]:
        layer.requires_grad_(False)
    swapper = _scheduler(LAYERS, DEPTH)
    swapper.total = LAYERS
    swapper._step_peak, swapper._steps, swapper._settled = {}, 0, True
    swapper._owner = swapper._tot = swapper._experts = None
    swapper._auto = swapper._auto_switched = swapper._auto_codec = swapper._step_queued = False
    swapper._rekey = swapper._hook_state = lambda *args: None
    swapper._install_hooks(layers)
    layers._unsloth_block_swap = swapper
    model._unsloth_frozen_prefix = True   # set by unsloth's install_frozen_prefix_skip
    return swapper


def _check(model, swapper, batches, items, replays):
    losses, grads = _standard(model, batches, items)
    lm.layer_major_stats(reset = True)
    before = sum(block.fetches for block in swapper.blocks)
    new_losses, new_grads = _layer_major(model, batches, items, swapper = swapper)
    _assert_same(grads, new_grads)
    assert all(torch.equal(a, b) for a, b in zip(losses, new_losses, strict = True))
    assert lm.layer_major_stats()["recomputes"] == replays
    assert not swapper._backward_cut and not getattr(swapper, "_held", None) and not swapper._grew
    assert all(swapper.blocks[i].resident for i in range(DEPTH))   # the next forward starts with these
    return sum(block.fetches for block in swapper.blocks) - before


@pytest.mark.parametrize("reentrant", [True, False])
def test_frozen_blocks_are_neither_fetched_nor_replayed_in_the_backward(reentrant, monkeypatch):
    model = _model(reentrant = reentrant, layers = LAYERS, arch = "qwen3")
    swapper = _swapped(model, _layers(model), frozen = 6)
    embedding = model.get_input_embeddings()
    hooks = len(embedding._forward_hooks)
    batches, items = _batches(n = MICRO)
    fetches = _check(model, swapper, batches, items, replays = MICRO * 2)
    monkeypatch.setenv("UNSLOTH_FROZEN_PREFIX_SKIP", "0")
    assert _check(model, swapper, batches, items, replays = MICRO * LAYERS) == fetches + 4
    assert len(embedding._forward_hooks) == hooks


@pytest.mark.parametrize("reentrant", [True, False])
@pytest.mark.parametrize("case", ["all layers", "one layer", "embedding", "head", "no embedding", "stand-in",
                                  "input gradient", "embedding gradient", "backward hook",
                                  "backward pre hook", "embedding backward hook",
                                  "global backward hook", "global backward pre hook"])
def test_a_needed_gradient_keeps_the_whole_backward(case, reentrant):
    model = _model(reentrant = reentrant, layers = LAYERS, arch = "qwen3", train_embed = case == "embedding",
                   train_head = case == "head")
    layers, embedding = _layers(model), model.get_input_embeddings()
    swapper = _swapped(model, layers, frozen = {"all layers": 0, "one layer": 7}.get(case, 6))
    batches, items = _batches(n = MICRO)
    seen, handle = [], None
    if case == "no embedding":
        def missing():
            raise NotImplementedError
        model.get_input_embeddings = missing
    elif case == "stand-in":
        layers[7]._unsloth_pipeline_stand_in = True
    elif case == "input gradient":
        for batch in batches:
            batch["inputs_embeds"] = embedding(batch.pop("input_ids")).detach().requires_grad_()
    elif case == "embedding gradient":
        embedding.register_forward_hook(
            lambda module, args, out: out.register_hook(lambda grad: seen.append(grad.clone())) and None)
    elif case == "backward hook":
        layers[2].mlp.register_full_backward_hook(lambda module, grads, out: seen.append(out[0].clone()))
    elif case == "backward pre hook":
        layers[2].mlp.register_full_backward_pre_hook(lambda module, out: seen.append(out[0].clone()))
    elif case == "embedding backward hook":
        embedding.register_full_backward_hook(lambda module, grads, out: seen.append(out[0].clone()))
    elif case == "global backward hook":
        handle = nn_module.register_module_full_backward_hook(
            lambda module, grads, out: seen.append(out[0].clone()) if module is layers[2].mlp else None)
    elif case == "global backward pre hook":
        handle = nn_module.register_module_full_backward_pre_hook(
            lambda module, out: seen.append(out[0].clone()) if module is layers[2].mlp else None)
    try:
        _check(model, swapper, batches, items, replays = MICRO * LAYERS)
    finally:
        if handle is not None:
            handle.remove()
    if case == "input gradient":
        assert all(batch["inputs_embeds"].grad is not None for batch in batches)
    if case.startswith(("embedding gradient", "backward", "embedding backward", "global")):
        assert len(seen) == 2 * MICRO and all(torch.equal(a, b) for a, b in zip(seen, seen[MICRO:]))


def test_an_aborted_window_leaves_nothing_behind():
    model = _model(layers = LAYERS, arch = "qwen3")
    swapper = _swapped(model, _layers(model), frozen = 6)
    hooks = len(model.get_input_embeddings()._forward_hooks)
    batches, items = _batches(n = MICRO)

    def stop():
        raise lm.LayerMajorAbort("test")

    fns = [lambda: _step(model, batches[0], items), stop]
    losses, why = lm.run_layer_major(_layers(model), fns, swapper = swapper, model = model)
    assert losses is None and why and not _grads(model)
    assert len(model.get_input_embeddings()._forward_hooks) == hooks and not swapper._backward_cut
    _check(model, swapper, batches, items, replays = MICRO * 2)


@pytest.mark.parametrize("reentrant", [True, False])
def test_an_ordinary_step_ends_at_the_cut(reentrant):
    """What unsloth's _frozen_prefix.py does around a forward: the frozen layers stay out of the graph."""
    runs = {}
    for cut in (0, 6):
        model = _model(reentrant = reentrant, layers = LAYERS, arch = "qwen3")
        layers = _layers(model)
        swapper = _swapped(model, layers, frozen = 6)
        assert swapper.end_backward_at(cut) and swapper._backward_cut == cut
        if cut:
            model.get_input_embeddings().register_forward_hook(lambda module, args, out: out.detach())
            for layer in layers[:cut]:
                layer.gradient_checkpointing = False

            def leaf(module, args, out):
                hidden = out[0] if isinstance(out, tuple) else out
                hidden = hidden.detach().requires_grad_()
                return (hidden, *out[1:]) if isinstance(out, tuple) else hidden

            layers[cut - 1].register_forward_hook(leaf)
        batches, items = _batches(n = MICRO)
        _step(model, batches[0], items)
        before = sum(block.fetches for block in swapper.blocks)
        for step in (1, 2):
            assert swapper._steps == step and not any(block.pending for block in swapper.blocks)
            assert all(swapper.blocks[i].resident for i in range(DEPTH)) and not swapper._grew
            _step(model, batches[1], items)
        runs[cut] = _grads(model), sum(block.fetches for block in swapper.blocks) - before
    _assert_same(runs[0][0], runs[6][0])
    # Forward: all but the 2 fetched before it. Backward: from 5 to 0, or none and the first 2 again.
    assert runs[0][1] == 2 * 12 and runs[6][1] == 2 * 8


def test_cuts_that_cannot_be_scheduled_are_refused():
    swapper = _scheduler(LAYERS, DEPTH)
    assert [swapper.end_backward_at(layer) for layer in (1, 2, 6, 7, LAYERS)] == [False, True, True, False, False]
    assert not swapper._backward_cut
    swapper.end_backward_at(6)
    with swapper.layer_major_window():
        assert not swapper.end_backward_at(3) and swapper._backward_cut == 6
    assert not swapper._backward_cut
    swapper.spans_devices = True
    assert not swapper.end_backward_at(4)
