# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""A forward whose graph is dropped must not keep the in-backward optimizer from freeing a gradient in the backward."""

import sys
import types

import pytest
import torch
from test_grpo_policy_token_caps import ROWS, _env, _Model, _prefix_grouper, _run  # noqa: F401

import unsloth_zoo.rl_replacements as rr
from unsloth_zoo import vision_dedup
from unsloth_zoo.weight_uses import WeightUses


class _Optimizer:
    """Counts a model's forwards as unsloth.optimizers.auto_fit.InBackwardOptimizer does: none of a model call without gradients."""
    def __init__(self, model, monkeypatch, armed = True):
        self._armed, self._calls, self.names = armed, {}, {id(m): n for n, m in model.named_modules()}
        self.no_grad = False
        active = {id(p): self for p in model.parameters()}
        monkeypatch.setitem(sys.modules, "unsloth.optimizers.auto_fit", types.SimpleNamespace(_ACTIVE = active))

        def count(module, args):
            if module is model:
                self.no_grad = not torch.is_grad_enabled()
            if not self.no_grad:
                self._calls[id(module)] = self._calls.get(id(module), 0) + 1

        for module in model.modules():
            module.register_forward_pre_hook(count)

    def uses(self):
        return {self.names[k]: n for k, n in self._calls.items()}


class _Failing(_Model):
    """Its forward of one kind fails once its graph is there, or returns other values."""
    fails = wrong = fails_check = None

    def forward(self, **kwargs):
        out = super().forward(**kwargs)
        if self.calls[-1][0] == self.fails and torch.is_grad_enabled():
            raise RuntimeError("no kernel")
        if self.calls[-1][0] == self.fails_check and not torch.is_grad_enabled():
            raise RuntimeError("no kernel")
        if self.calls[-1][0] == self.wrong:
            out.logits = out.logits * -50
        return out


def _verified(monkeypatch):
    """PrefixGrouper as in the first step: checked against the packed forward."""
    _prefix_grouper(monkeypatch)
    funcs = list(rr.grpo_accumulated_loss._pg_funcs)
    funcs[2] = lambda: True
    monkeypatch.setattr(rr.grpo_accumulated_loss, "_pg_funcs", tuple(funcs), raising = False)


@pytest.mark.parametrize(
    "case, kinds",
    [
        ("checked prefix grouper", ["packed", *["padded"] * ROWS, "grouped", "grouped"]),
        ("packed fails", ["packed", "padded"]),
        ("packed is wrong", ["packed", *["padded"] * ROWS, "padded"]),
        ("prefix grouper fails", ["grouped", "padded"]),
        ("both run", ["packed", *["padded"] * ROWS, "grouped", "grouped", "padded"]),
    ],
)
def test_a_dropped_forward_is_no_use(monkeypatch, case, kinds):
    monkeypatch.setenv("UNSLOTH_GRPO_PREFIX_GROUPER", "0")
    if case in ("checked prefix grouper", "both run"):
        _verified(monkeypatch)
    elif case == "prefix grouper fails":
        _prefix_grouper(monkeypatch)
    model, result = _Failing(), {}
    model.fails = {"packed fails": "packed", "prefix grouper fails": "grouped", "both run": "grouped"}.get(case)
    model.wrong = {"packed is wrong": "packed"}.get(case)
    optimizer = _Optimizer(model, monkeypatch)
    _run(mini_batch = 1, model = model, result = result)
    assert [kind for kind, _ in model.calls] == kinds
    assert optimizer.uses() == {"": 1, "emb": 1, "mix": 1}


@pytest.mark.parametrize("how", ["wrong", "fails_check"])
def test_the_packed_forward_counts_when_its_check_rejects_the_shared_one(monkeypatch, how):
    """The loss still reads the packed forward here: forgetting it would step a weight twice."""
    monkeypatch.setenv("UNSLOTH_GRPO_PREFIX_GROUPER", "0")
    _verified(monkeypatch)
    model = _Failing()
    setattr(model, how, "grouped")
    optimizer = _Optimizer(model, monkeypatch)
    _run(mini_batch = 1, model = model)
    assert [kind for kind, _ in model.calls] == ["packed", *["padded"] * ROWS, "grouped"]
    assert optimizer.uses() == {"": 1, "emb": 1, "mix": 1}


def test_forwards_that_the_loss_reads_all_count(monkeypatch):
    monkeypatch.setenv("UNSLOTH_GRPO_PREFIX_GROUPER", "0")
    model = _Model()
    optimizer = _Optimizer(model, monkeypatch)
    _run(mini_batch = 2, model = model)
    assert model.calls[-1][0] == "padded" or "packed" in [k for k, _ in model.calls]
    assert optimizer.uses() == {"": 2, "emb": 2, "mix": 2}


class _Tower(torch.nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.proj, self.kind, self.n = torch.nn.Linear(6, 5), kind, 0

    def get_image_features(self, pixel_values):
        self.n += 1
        out = self.proj(pixel_values)
        if self.kind == "unmappable" and self.n == 1:
            return out[:1]
        return out * -3 if self.kind == "wrong" and self.n == 1 else out[:, None].repeat(1, 2, 1)

    def forward(self, pixel_values):
        return self.get_image_features(pixel_values).square().sum()


@pytest.mark.parametrize("kind, encoded", [("right", 2), ("wrong", 3), ("unmappable", 2)])
def test_the_check_of_shared_images_is_no_use(monkeypatch, kind, encoded):
    model = _Tower(kind)
    assert vision_dedup.install_image_dedup(model) == 1
    optimizer = _Optimizer(model, monkeypatch)
    model(torch.rand(2, 6)[[0, 0, 1, 1]]).backward()
    assert model.n == encoded
    assert optimizer.uses() == {"": 1, "proj": 1}


@pytest.mark.parametrize("module", [None, types.SimpleNamespace(), types.SimpleNamespace(_ACTIVE = {})])
def test_nothing_to_do_without_the_optimizer(monkeypatch, module):
    monkeypatch.setitem(sys.modules, "unsloth.optimizers.auto_fit", module)
    WeightUses(_Model()).restore()


def test_an_optimizer_that_waits_is_left_alone(monkeypatch):
    model = _Model()
    optimizer = _Optimizer(model, monkeypatch, armed = False)
    before = WeightUses(model)
    optimizer._calls = {1: 1}
    before.restore()
    assert optimizer._calls == {1: 1}
