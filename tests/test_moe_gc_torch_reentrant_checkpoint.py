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

"""use_gradient_checkpointing = True, and "unsloth" below 512 tokens, run torch's reentrant checkpoint instead of
Unsloth's. Its recompute must still differentiate the experts the first (no-grad) pass picked."""

import os
import sys

import pytest
import torch
import torch.utils.checkpoint as torch_checkpoint

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
sys.path.insert(0, os.path.dirname(__file__))

import unsloth_zoo.gradient_checkpointing as gcm
from unsloth_zoo.gradient_checkpointing import MOE_GC_ROUTING_STATS
from test_moe_gc_same_routing import T, H, ToyMoE, _reference


def _torch_checkpoint_function():
    for klass in torch_checkpoint.CheckpointFunction.__mro__:
        if klass.__module__ == "torch.utils.checkpoint" and klass.__name__ == "CheckpointFunction":
            return klass
    return getattr(torch_checkpoint, "_old_CheckpointFunction")


@pytest.fixture(autouse = True)
def _torch_reentrant(monkeypatch):
    # Torch's own reentrant Function, as after unpatch_unsloth_smart_gradient_checkpointing on main.
    monkeypatch.setattr(torch_checkpoint, "CheckpointFunction", _torch_checkpoint_function())
    monkeypatch.delenv("UNSLOTH_MOE_GC_SAME_ROUTING", raising = False)
    MOE_GC_ROUTING_STATS.clear()
    yield
    assert getattr(gcm._GC_ROUTING_TLS, "frame", None) is None


def _run(layer, x):
    x = x.detach().clone().requires_grad_(True)
    out = torch_checkpoint.checkpoint(layer, x, use_reentrant = True)
    (out.float() ** 2).sum().backward()
    return layer.experts.grad.clone()


def _x():
    torch.manual_seed(0)
    return torch.randn(T, H)


def test_reentrant_recompute_takes_the_first_pass_experts():
    gcm.patch_checkpoint_function_routing()
    assert torch_checkpoint.CheckpointFunction.__name__ == "UnslothRoutingCheckpointFunction"
    x = _x()
    _, ref_experts, _ = _reference(0, x)
    MOE_GC_ROUTING_STATS.clear()
    grads = _run(ToyMoE(0), x)
    assert MOE_GC_ROUTING_STATS["stored"] == 1 and MOE_GC_ROUTING_STATS["reused"] == 1, MOE_GC_ROUTING_STATS
    torch.testing.assert_close(grads, ref_experts)


def test_unpatching_unsloth_checkpoint_installs_the_routing_frames():
    # The path use_gradient_checkpointing = True and "unsloth" below 512 tokens take.
    gcm.unpatch_unsloth_smart_gradient_checkpointing()
    assert getattr(torch_checkpoint.CheckpointFunction, "_unsloth_routing", False)
    gcm.patch_checkpoint_function_routing()   # idempotent
    assert torch_checkpoint.CheckpointFunction.__mro__[1] is _torch_checkpoint_function()


def test_torch_reentrant_alone_differentiates_the_recompute_experts():
    # Without the frames (main) the grad-mode swing reaches the expert grads: the check above can fail.
    x = _x()
    _, ref_experts, _ = _reference(0, x)
    grads = _run(ToyMoE(0), x)
    assert MOE_GC_ROUTING_STATS == {}
    assert float((grads - ref_experts).abs().max()) > 1e-2


def test_kill_switch(monkeypatch):
    monkeypatch.setenv("UNSLOTH_MOE_GC_SAME_ROUTING", "0")
    gcm.patch_checkpoint_function_routing()
    x = _x()
    _, ref_experts, _ = _reference(0, x)
    grads = _run(ToyMoE(0), x)
    assert MOE_GC_ROUTING_STATS == {}
    assert float((grads - ref_experts).abs().max()) > 1e-2
