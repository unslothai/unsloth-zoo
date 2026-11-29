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

"""Layer-major window providers (LayerMajorProvider): the hooks a weight layout with collectives (FSDP2 sharded
units) gets, in order, on a tiny Llama with LoRA (CPU): begin, forward_end per layer after its last micro-batch,
backward_start, backward_end per layer in reverse, finish after the commit vote; rollback on every abandoned window
and drain before a rank's forward vote when it stops early (also when the window is refused up front); the extra
"backward" vote; strict_backward raising errors inside the decoder backward; provider-owned decoder hooks accepted.
Gradients stay bitwise those of standard accumulation."""

import functools
import importlib.util
import os
import sys

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("peft")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_block_swap_layer_major import (  # noqa: E402
    _Votes,
    _assert_same,
    _batches,
    _grads,
    _layers,
    _model,
    _standard,
    _step,
    lm,
)


class _Log(lm.LayerMajorProvider):
    def __init__(self, events, backward_vote = False, strict = False):
        self.events = events
        self.vote_before_backward = backward_vote
        self.strict_backward = strict

    def begin(self):
        self.events.append(("begin",))

    def forward_end(self, l):
        self.events.append(("forward_end", l))

    def backward_start(self):
        self.events.append(("backward_start",))

    def backward_end(self, l):
        self.events.append(("backward_end", l))

    def input_backward_end(self, m):
        self.events.append(("input_backward_end", m))

    def finish(self):
        self.events.append(("finish",))

    def rollback(self):
        self.events.append(("rollback",))

    def drain(self):
        self.events.append(("drain",))


def _run(model, batches, items, provider, agree = None, fns = None):
    model.zero_grad(set_to_none = True)
    fns = fns or [lambda b = b: _step(model, b, items) for b in batches]
    return lm.run_layer_major(_layers(model), fns, model = model, agree = agree, provider = provider)


def test_hooks_in_order_and_bitwise():
    model = _model()
    batches, items = _batches(3)
    ref_losses, ref = _standard(model, batches, items)
    events = []
    losses, why = _run(model, batches, items, _Log(events))
    assert why is None, why
    assert [float(x) for x in losses] == [float(x) for x in ref_losses]
    _assert_same(_grads(model), ref)
    L = len(_layers(model))
    assert events == (
        [("begin",)]
        + [("forward_end", l) for l in range(L)]
        + [("backward_start",)]
        + [("backward_end", l) for l in reversed(range(L))]
        # LoRA's enable_input_require_grads: the input side is backpropagated (to a frozen embedding) per micro-batch.
        + [("input_backward_end", m) for m in range(3)]
        + [("finish",)]
    )


def test_input_backward_hook_per_micro_batch_with_a_trainable_embedding():
    model = _model(train_embed = True)
    batches, items = _batches(3)
    _, ref = _standard(model, batches, items)
    events = []
    losses, why = _run(model, batches, items, _Log(events))
    assert why is None, why
    _assert_same(_grads(model), ref)
    L = len(_layers(model))
    tail = events[events.index(("backward_end", 0)) + 1 :]
    assert tail == [("input_backward_end", m) for m in range(3)] + [("finish",)]
    assert events.index(("backward_end", 0)) == 1 + L + 1 + L - 1


def test_backward_vote_between_the_loss_parts_and_the_decoder_backward():
    model = _model()
    batches, items = _batches(2)
    _, ref = _standard(model, batches, items)
    events = []
    votes = _Votes(events)
    losses, why = _run(model, batches, items, _Log(events, backward_vote = True), agree = votes)
    assert why is None, why
    _assert_same(_grads(model), ref)
    stages = [s for ok, s in votes.calls]
    assert stages == ["forward", "backward", "commit"]
    assert events.index(("vote", "backward")) < events.index(("backward_start",))
    assert events.index(("vote", "commit")) < events.index(("finish",))


@pytest.mark.parametrize("stage", ["forward", "backward", "commit"])
def test_another_rank_voting_no_rolls_back_without_finish(stage):
    model = _model()
    batches, items = _batches(2)
    events = []
    votes = _Votes(events, **{stage: False})
    losses, why = _run(model, batches, items, _Log(events, backward_vote = True), agree = votes)
    assert losses is None and why == "another rank stopped its layer-major window"
    assert ("rollback",) in events and ("finish",) not in events
    # Every rank votes once per stage until a vote fails: the stages after it are not voted.
    stages = [s for ok, s in votes.calls]
    assert stages == ["forward", "backward", "commit"][: ["forward", "backward", "commit"].index(stage) + 1]
    # Only a rank that stops before the forward vote drains (the others issue their forward's collectives).
    assert ("drain",) not in events
    assert _grads(model) == {}


def test_a_local_forward_abort_drains_before_its_forward_vote():
    model = _model()
    batches, items = _batches(2)
    events = []
    votes = _Votes(events)
    real = lm._Window.layer_call

    def call(window, layer, orig_call, args, kwargs):
        if window.index.get(id(layer)) == 1:
            window._abort("injected")
        return real(window, layer, orig_call, args, kwargs)

    lm._Window.layer_call = call
    try:
        losses, why = _run(model, batches, items, _Log(events, backward_vote = True), agree = votes)
    finally:
        lm._Window.layer_call = real
    assert losses is None and why == "injected"
    assert events.index(("rollback",)) < events.index(("drain",)) < events.index(("vote", "forward"))
    assert [ok for ok, s in votes.calls] == [False] and _grads(model) == {}


def test_a_refused_window_drains_and_votes():
    """Refused before begin() (another window holds the lock): the layout still drains before the forward vote."""
    model = _model()
    batches, items = _batches(2)
    events = []
    votes = _Votes(events)
    assert lm._WINDOW_LOCK.acquire(blocking = False)
    try:
        losses, why = _run(model, batches, items, _Log(events), agree = votes)
    finally:
        lm._WINDOW_LOCK.release()
    assert losses is None and "another layer-major window" in why
    assert events == [("drain",), ("vote", "forward")]


@pytest.mark.parametrize("strict", [False, True])
def test_strict_backward_raises_an_error_inside_the_decoder_backward(strict):
    model = _model()
    batches, items = _batches(2)
    events = []
    mlp = _layers(model)[1].mlp
    real = mlp.forward

    def oom(*args, **kwargs):
        if torch.is_grad_enabled():
            raise torch.OutOfMemoryError("simulated")
        return real(*args, **kwargs)

    mlp.forward = oom
    try:
        if strict:
            with pytest.raises(torch.OutOfMemoryError):
                _run(model, batches, items, _Log(events, strict = True))
        else:
            losses, why = _run(model, batches, items, _Log(events))
            assert losses is None and "out of memory" in why
    finally:
        del mlp.forward
    assert ("rollback",) in events and ("finish",) not in events
    assert _grads(model) == {}


def test_a_local_recompute_mismatch_runs_the_input_backward_before_rolling_back():
    """A recompute that differs from its forward on one rank only is found after the decoder backward: that rank still
    runs the input-side backward and its provider hooks (where the other ranks may issue collectives), then votes no
    at commit and rolls back. (No checkpointing: the window's recompute is checked against its forward.)"""
    model = _model()
    model.get_base_model().gradient_checkpointing_disable()
    batches, items = _batches(2)
    _standard(model, batches, items)   # graphs a compiled helper builds on first use, outside the window
    events = []
    votes = _Votes(events)
    real = lm._differs
    lm._differs = lambda a, b: torch.ones((), dtype = torch.bool, device = a.device)
    try:
        losses, why = _run(model, batches, items, _Log(events, backward_vote = True, strict = True), agree = votes)
    finally:
        lm._differs = real
    assert losses is None and "changed the hidden states" in why
    inputs = [i for i, e in enumerate(events) if e[0] == "input_backward_end"]
    assert len(inputs) == 2 and max(inputs) < events.index(("rollback",)) < events.index(("vote", "commit"))
    assert [ok for ok, s in votes.calls] == [True, True, False] and _grads(model) == {}


def test_provider_owned_decoder_hooks_are_accepted():
    model = _model()
    batches, items = _batches(2)
    _, ref = _standard(model, batches, items)

    class Owner:
        def hook(self, module, args):
            return None

    owner = Owner()
    handles = [layer.register_forward_pre_hook(owner.hook) for layer in _layers(model)]
    try:
        losses, why = _run(model, batches, items, None)
        assert losses is None and "forward hooks" in why

        class Owns(lm.LayerMajorProvider):
            def owns_hook(self, hook):
                return getattr(hook, "__self__", None) is owner

        losses, why = _run(model, batches, items, Owns())
        assert why is None, why
        _assert_same(_grads(model), ref)
    finally:
        for h in handles:
            h.remove()


def test_no_provider_keeps_two_votes():
    model = _model()
    batches, items = _batches(2)
    votes = _Votes()
    losses, why = _run(model, batches, items, None, agree = votes)
    assert why is None
    assert [s for ok, s in votes.calls] == ["forward", "commit"]
