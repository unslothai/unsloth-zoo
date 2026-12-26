# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth team. All rights reserved.
"""A compiled training step keeps weights and optimizer state in their places when a model remembers positions."""

import gc
import weakref

import pytest

mx = pytest.importorskip("mlx.core")
if not isinstance(getattr(mx, "array", None), type) or "mlx" not in type(mx.array(0)).__module__:
    pytest.skip("needs MLX itself", allow_module_level = True)

import mlx.nn as nn
from unsloth_zoo.mlx.utils import compile_step


class _Remembers(nn.Module):
    """As mlx-vlm's Qwen models: a forward sets or clears what the last generation left."""

    def __init__(self, sets):
        super().__init__()
        self.first, self._rope_deltas, self._position_ids = mx.array([1.0]), None, None
        self.last, self.sets = mx.array([2.0]), sets

    def __call__(self, x):
        self._rope_deltas = x + 99 if self.sets else None
        return x * self.first * self.last


@pytest.mark.parametrize("sets", [False, True])
def test_weights_and_optimizer_stay_in_place_when_answers_are_written_between_steps(sets):
    def run(compiled):
        model = nn.Module()
        model.language_model, model.head = _Remembers(sets), mx.array([3.0])
        language, optimizer, losses = model.language_model, {"moment": mx.array([1000.0]), "rate": mx.array([0.5])}, []

        def step(x):
            loss = language(x) * model.head
            language.first, language.last, model.head = language.first + 10, language.last + 10, model.head + 10
            optimizer["moment"] = optimizer["moment"] + 1
            return loss

        state = [model.state, optimizer]
        run = compile_step(step, model, inputs = state, outputs = state) if compiled else step
        for remembered in (True, False, True, True, False, False, True):
            language._rope_deltas = mx.array([[7.0]]) if remembered else None
            language._position_ids = mx.array([[1.0, 2.0]]) if remembered else None
            losses.append(run(mx.array([1.0])).item())
        return losses, [v.tolist() for v in (language.first, language.last, model.head, optimizer["moment"], optimizer["rate"])]

    assert run(True) == run(False)


class _KeepsMemo(nn.Module):
    """An entry that this library does not know."""

    def __init__(self, change):
        super().__init__()
        self.first, self._memo, self.last, self.change = mx.array([1.0]), None, mx.array([2.0]), change

    def __call__(self, x):
        if self.change != "keeps":
            self._memo = x + 99 if self.change == "sets" else None
        return x * self.first * self.last


@pytest.mark.parametrize("change", ["sets", "clears", "keeps"])
def test_an_entry_nobody_knows_moves_no_value_and_costs_a_trace_only_when_the_names_change(change):
    def run(compiled):
        model, optimizer, traces, losses = _KeepsMemo(change), {"moment": mx.array([1000.0])}, [], []

        def step(x):
            traces.append(1)
            loss = model(x)
            model.first, model.last, optimizer["moment"] = model.first + 10, model.last + 10, optimizer["moment"] + 1
            return loss

        state = [model.state, optimizer]
        run = compile_step(step, model, inputs = state, outputs = state) if compiled else step
        for memo in (True, False, True, True, False, False, True):
            model._memo = mx.array([7.0]) if memo else None
            losses.append(run(mx.array([1.0])).item())
        return losses, [v.tolist() for v in (model.first, model.last, optimizer["moment"])], len(traces)

    (losses, values, traces), (want_losses, want_values, _) = run(True), run(False)
    assert (losses, values) == (want_losses, want_values)
    assert traces <= (2 if change == "keeps" else 5)


def test_a_steady_state_is_traced_once_for_each_shape():
    model, optimizer, traces = nn.Linear(2, 2), {"moment": mx.array([0.0])}, []

    def step(x):
        traces.append(x.shape)
        model.weight, optimizer["moment"] = model.weight + 1, optimizer["moment"] + 1
        return model(x)

    state = [model.state, optimizer]
    run = compile_step(step, model, inputs = state, outputs = state)
    for rows in (1, 3, 1, 1, 3):
        mx.eval(run(mx.ones((rows, 2))))
    assert len(traces) == 2 and optimizer["moment"].item() == 5


def test_the_model_is_freed_with_the_step():
    def build():
        model = _Remembers(False)
        state = [model.state]
        run = compile_step(lambda x: model(x), model, inputs = state, outputs = state)
        mx.eval(run(mx.array([1.0])))
        return run, weakref.ref(model)

    gc.disable()
    try:
        run, model = build()
        assert model() is not None
        del run
        assert model() is None
    finally:
        gc.enable()
