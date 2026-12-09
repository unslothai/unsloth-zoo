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


"""Routing replay in a compiled tiled MoE block: torch.compile unrolls the tiles, so no Python global names the running
tile at run time. The replay must still follow each tile's rows, with and without the tiles' checkpoints, in one graph
and without a recompile per step. CPU only."""

import importlib.util
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(__file__))
from test_routing_replay_sequence_tiling import (  # noqa: E402
    NUM_EXPERTS, NUM_LAYERS, _install, _model, _natural_ids, _policy_update, _request, _rollout, _tile, r2, r3,  # noqa: F401
)

import unsloth_zoo.routing_replay as rr  # noqa: E402
from transformers.models.qwen3_moe import modeling_qwen3_moe  # noqa: E402

PROMPT, COMPLETION = [5, 6, 7], [30, 31, 32, 33]


class _Counter:
    """Graphs compiled (a recompile adds one) on top of a real backend."""

    def __init__(self, backend):
        from torch._dynamo.testing import CompileCounterWithBackend
        self.inner = CompileCounterWithBackend(backend)

    def __call__(self, gm, example_inputs):
        return self.inner(gm, example_inputs)

    @property
    def frames(self):
        return self.inner.frame_count


def _pristine_qwen3_moe():
    spec = importlib.util.find_spec(modeling_qwen3_moe.__name__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse = True)
def _fresh_dynamo(monkeypatch):
    monkeypatch.setattr(rr, "_VLLM_WEIGHTS_PACKED", False)  # another test may have built a packing engine
    # Unrolled tiles: the default outside Unsloth's compiled blocks.
    monkeypatch.setenv("UNSLOTH_TILED_COMPILE", "unroll")
    # A block Dynamo traces whole: transformers' own forwards, not Unsloth's patched ones (they keep the experts
    # eager, a graph break inside the tile).
    for name, cls in vars(_pristine_qwen3_moe()).items():
        live = getattr(modeling_qwen3_moe, name, None)
        if isinstance(cls, type) and issubclass(cls, torch.nn.Module) and isinstance(live, type) and "forward" in vars(cls):
            monkeypatch.setattr(live, "forward", cls.forward)
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _forced():
    natural = _natural_ids(_model(), PROMPT + COMPLETION)
    forced = (natural + 3) % NUM_EXPERTS
    forced[-1] = natural[-1]
    return natural, forced


def _compile_blocks(model, backend, dynamic):
    counter = _Counter(backend)
    for layer in model.model.layers:
        layer.mlp.compile(backend = counter, fullgraph = True, dynamic = dynamic)
    return counter


def _r3_step(model, forced, ids, grad):
    """(logits, grads, changed selections of the forward). Counted before backward: a tile's checkpoint
    recompute routes again, and whether a compiled backend recomputes depends on the backend and torch."""
    rr._STATE.changed = None
    rr.record_routed_experts([_request(PROMPT, COMPLETION, forced.numpy())])
    if not grad:
        with torch.no_grad():
            logits = model(input_ids = torch.tensor([ids])).logits
        return logits, None, rr.routing_replay_stats()["changed_selections"]
    logits = model(input_ids = torch.tensor([ids])).logits
    changed = rr.routing_replay_stats()["changed_selections"]
    logits.float().pow(2).mean().backward()
    grads = [p.grad.clone() for p in (model.model.embed_tokens.weight, model.model.layers[1].mlp.gate.weight)]
    model.zero_grad()
    return logits.detach(), grads, changed


def _r3_run(forced, compiled, grad, backend = "eager", dynamic = False, steps = 2):
    m = _model()
    m.train()
    m.model.embed_tokens.weight.requires_grad_(True)
    _tile(m)
    rr.reset_routing_replay()
    _install(m)
    # The first replayed forward runs eagerly in the hook (it picks the router's weight formula).
    _r3_step(m, forced, PROMPT + COMPLETION, True)
    counter = _compile_blocks(m, backend, dynamic) if compiled else None
    out = []
    for _ in range(steps):
        out.append(_r3_step(m, forced, PROMPT + COMPLETION, grad))
    return out, counter


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize("backend, dynamic", [("eager", False), ("aot_eager", False), ("aot_eager", True)])
def test_r3_compiled_tiled_block_replays_like_eager(r3, monkeypatch, grad, backend, dynamic, packed):
    # packed: the engine packs rollout weights, so the compiled hook traces the straight-through weights too.
    monkeypatch.setattr(rr, "_VLLM_WEIGHTS_PACKED", packed)
    natural, forced = _forced()
    eager, _ = _r3_run(forced, False, grad)
    compiled, counter = _r3_run(forced, True, grad, backend, dynamic)
    assert eager[-1][2] > 0
    for (logits_e, grads_e, changed_e), (logits_c, grads_c, changed_c) in zip(eager, compiled):
        # The compiled tiles route to the rollout's experts: as many selections changed as eagerly.
        assert changed_c == changed_e
        torch.testing.assert_close(logits_c, logits_e, rtol = 1e-4, atol = 1e-5)
        if grad:
            for a, b in zip(grads_c, grads_e):
                torch.testing.assert_close(a, b, rtol = 1e-4, atol = 1e-5)
    # fullgraph: no graph break; one graph for both blocks and every step.
    assert counter.frames == 1


def test_r3_compiled_tiled_block_does_not_recompile_per_length(r3):
    _, forced = _forced()
    m = _model()
    m.train()
    _tile(m)
    rr.reset_routing_replay()
    _install(m)
    _r3_step(m, forced, PROMPT + COMPLETION, True)
    counter = _compile_blocks(m, "aot_eager", True)
    frames = []
    for n in (4, 3, 2, 4, 3):
        completion = COMPLETION[:n]
        rr._STATE.changed = None
        rr.record_routed_experts([_request(PROMPT, completion, forced[: len(PROMPT) + n].numpy())])
        logits = m(input_ids = torch.tensor([PROMPT + completion])).logits
        logits.float().pow(2).mean().backward()
        assert rr.routing_replay_stats()["changed_selections"] > 0
        frames.append(counter.frames)
    # One graph per tile count (unrolled); a length seen before compiles nothing new.
    assert frames[3:] == [frames[2]] * 2, frames


def _r2_cycle(model, input_ids, mask, update):
    model.eval()
    with torch.no_grad():
        model(input_ids = input_ids, attention_mask = mask)
    assert rr.routing_replay_stats()["r2_recorded"] >= 2
    if update:
        _policy_update(model)
    model.train()
    out = model(input_ids = input_ids, attention_mask = mask).logits
    out.float().pow(2).mean().backward()
    grad = model.model.layers[1].mlp.gate.weight.grad.clone()
    model.zero_grad()
    return out.detach()[mask.bool()], grad


def _r2_run(compiled, backend = "eager"):
    model = _model()
    _tile(model)
    _install(model)
    _rollout(model)
    input_ids = torch.tensor([[PAD_ID, PAD_ID, 5, 6, 7, 30, 31, 32], [8, 9, 10, 11, 40, 41, 42, 43]])
    mask = (input_ids != PAD_ID).long()
    # The first replayed forward runs eagerly in the hook (it picks the router's weight formula).
    _r2_cycle(model, input_ids, mask, False)
    counter = _compile_blocks(model, backend, False) if compiled else None
    out = _r2_cycle(model, input_ids, mask, True)
    if compiled:
        assert counter.frames <= 2  # one graph per grad mode
    return out


PAD_ID = 0


@pytest.mark.parametrize("backend", ["eager", "aot_eager"])
def test_r2_compiled_tiled_block_replays_the_old_forward_experts(r2, backend):
    eager = _r2_run(False)
    rr.reset_routing_replay()
    torch._dynamo.reset()
    compiled = _r2_run(True, backend)
    torch.testing.assert_close(compiled[0], eager[0], rtol = 1e-4, atol = 1e-5)
    torch.testing.assert_close(compiled[1], eager[1], rtol = 1e-4, atol = 1e-5)
