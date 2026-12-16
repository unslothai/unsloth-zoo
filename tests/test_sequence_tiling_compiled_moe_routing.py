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

"""Sequence tiling traced by a user fullgraph compile ("unroll"): each tile is a checkpoint higher order op, which the
compiled backward recomputes. That recompute must not run the MoE routing again past the checkpoint replay: the
gradient has to go through the experts the first (no-grad) pass picked."""

import os
import sys

import pytest
import torch

os.environ.setdefault("UNSLOTH_IS_PRESENT", "1")
sys.path.insert(0, os.path.dirname(__file__))

import unsloth_zoo.gradient_checkpointing as gcm
from unsloth_zoo.gradient_checkpointing import MOE_GC_ROUTING_STATS, Unsloth_Gradient_Checkpointer
from unsloth_zoo.sequence_tiling import tiled_call
from test_moe_gc_same_routing import T, H, ToyMoE, _reference

pytest.importorskip("torch.utils.checkpoint").create_selective_checkpoint_contexts


@pytest.fixture(autouse = True)
def _clean(monkeypatch):
    monkeypatch.setenv("UNSLOTH_TILED_COMPILE", "unroll")
    monkeypatch.delenv("UNSLOTH_MOE_GC_SAME_ROUTING", raising = False)
    MOE_GC_ROUTING_STATS.clear()
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()
    assert getattr(gcm._GC_ROUTING_TLS, "frame", None) is None


@pytest.mark.parametrize("backend", ["aot_eager", "inductor"])
def test_compiled_tiles_take_the_first_pass_experts(backend, monkeypatch):
    if backend == "inductor" and sys.platform == "win32":
        pytest.skip("no C compiler for Inductor's CPU kernels")
    calls = {"n": 0}
    original = gcm._checkpoint_route_eager

    def counting(*args, **kwargs):
        calls["n"] += 1
        return original(*args, **kwargs)
    monkeypatch.setattr(gcm, "_checkpoint_route_eager", counting)

    torch.manual_seed(0)
    x = torch.randn(T, H)
    _, ref_experts, _ = _reference(0, x)
    layer = ToyMoE(0)
    compiled = torch.compile(lambda h: tiled_call(layer, h, n_tiles = 2), backend = backend, fullgraph = True)
    xi = x.clone().requires_grad_(True)
    out = Unsloth_Gradient_Checkpointer.apply(compiled, xi)
    (out.float() ** 2).sum().backward()
    assert MOE_GC_ROUTING_STATS["stored"] == 2 and MOE_GC_ROUTING_STATS["reused"] == 2, MOE_GC_ROUTING_STATS
    # First pass and replay, two tiles each: the compiled backward reads the saved routing, it does not rerun it.
    assert calls["n"] == 4, calls
    torch.testing.assert_close(layer.experts.grad, ref_experts)
