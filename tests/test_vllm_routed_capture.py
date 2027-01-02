# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import unsloth_zoo.routing_replay as rr
import unsloth_zoo.vllm_routed_capture as vc

LAYERS, EXPERTS, TOP_K, STEP = 3, 16, 2, 12


def _bind(model, capture):
    model.capture_fns = [partial(capture.capture, layer) for layer in range(LAYERS)]


def _truth(tokens, upto):
    """Routes that depend on the whole history, like a model's."""
    history = hash(tuple(tokens[: upto + 1])) % (2**31)
    g = torch.Generator().manual_seed(history)
    ids = torch.stack([torch.randperm(EXPERTS, generator = g)[:TOP_K] for _ in range(LAYERS)])
    return ids, torch.rand((LAYERS, TOP_K), generator = g)


class _Engine:
    """Schedules like vLLM: chunked prefill, prefix hits, a preemption, a step after a request's last token."""

    @torch.inference_mode()  # as in vLLM, while generate's wrapper collects the rows outside it
    def __init__(self, monkeypatch, log_rows = 16):
        monkeypatch.setattr(vc, "_LOG_ROWS", log_rows)
        self.model = torch.nn.Linear(1, 1)
        config = SimpleNamespace(scheduler_config = SimpleNamespace(max_num_batched_tokens = STEP))
        self.capture = vc._RolloutCapture(self.model, config, (LAYERS, EXPERTS, TOP_K), _bind)
        self.scheduler = vc._RolloutCaptureScheduler(self.capture)

    @torch.inference_mode()
    def step(self, batch):
        """batch: (request id, all tokens, first computed, count)"""
        rows = [_truth(tokens, i) for _, tokens, first, n in batch for i in range(first, first + n)]
        for layer, capture_fn in enumerate(self.model.capture_fns):
            capture_fn(torch.stack([r[0][layer] for r in rows]), torch.stack([r[1][layer] for r in rows]))
        assert self.capture.prepare_output(SimpleNamespace(
            req_ids = [b[0] for b in batch],
            query_start_loc_np = np.cumsum([0] + [b[3] for b in batch] + [0]).astype(np.int32),
            num_computed_tokens_np = np.array([b[2] for b in batch], dtype = np.int32),
        )) is None


def _output(engine, number, prompt, completion):
    return SimpleNamespace(
        prompt_token_ids = prompt,
        outputs = [SimpleNamespace(token_ids = completion, routed_experts = number)],
    )


def _check(routes, tokens, missing = ()):
    for i in range(len(tokens)):
        if i == len(tokens) - 1 or i in missing:
            assert (routes.ids[i] == -1).all() and np.isnan(routes.weights[i]).all()
            continue
        ids, weights = _truth(tokens, i)
        assert (routes.ids[i] == ids.numpy()).all(), i
        assert (routes.weights[i] == weights.numpy()).all(), i


def test_rows_of_a_rollout_end_up_at_their_sequences(monkeypatch):
    engine = _Engine(monkeypatch)
    engine.step([("warm-up", [1, 2, 3], 0, 3)])  # not recorded: outside generate
    engine.capture.start()
    engine.capture.recording = True
    a, b = list(range(20, 30)), list(range(20, 26)) + [90, 91]
    a_out, b_out = [5, 6, 7], [8, 9, 10, 11]
    take = lambda name: engine.scheduler.take_output(SimpleNamespace(request_id = name))
    engine.step([("a", a + a_out, 0, 8)])                         # a's prompt in two chunks
    engine.step([("a", a + a_out, 8, 2), ("b", b + b_out, 4, 4)])  # b hits 4 cached tokens
    number_a, number_b = take("a"), take("b")
    engine.step([("a", a + a_out, 10, 1), ("b", b + b_out, 8, 1)])
    assert take("a") is None
    engine.step([("b", [0] * 4 + (b + b_out)[4:], 4, 6)])          # preempted: other rows first ...
    engine.step([("b", b + b_out, 4, 6)])                          # ... the last computation counts
    engine.step([("a", a + a_out, 11, 1), ("b", b + b_out, 10, 1)])
    engine.step([("a", a + a_out + [0], 12, 1)])                   # async scheduling ran past a's last token
    engine.capture.recording = False
    outputs = [_output(engine, number_b, b, b_out), _output(engine, number_a, a, a_out), _output(engine, None, [1], [2])]
    vc.attach_routes(engine.capture, outputs)
    a_routes = outputs[1].outputs[0].routed_experts
    assert (a_routes.ids[12] == _truth(a + a_out + [0], 12)[0].numpy()).all()
    a_routes.ids[12], a_routes.weights[12] = -1, np.nan
    _check(a_routes, a + a_out)
    _check(outputs[0].outputs[0].routed_experts, b + b_out)        # the cached rows come from a
    assert outputs[2].outputs[0].routed_experts is None
    assert not engine.capture.steps and not engine.capture.chunks


def test_a_prefix_nobody_computed_stays_unrouted(monkeypatch):
    engine = _Engine(monkeypatch)
    engine.capture.recording = True
    tokens = list(range(30, 38))
    engine.step([("a", tokens, 4, 3)])
    outputs = [_output(engine, engine.scheduler.take_output(SimpleNamespace(request_id = "a")), tokens[:7], tokens[7:])]
    vc.attach_routes(engine.capture, outputs)
    _check(outputs[0].outputs[0].routed_experts, tokens, missing = range(4))


def test_recorded_rows_match_vllms_own_capture(monkeypatch):
    monkeypatch.setenv(rr.ROUTING_REPLAY_ENV, "1")
    tokens = [3, 4, 5, 6, 7]
    ids = torch.stack([_truth(tokens, i)[0] for i in range(4)])
    weights = torch.stack([_truth(tokens, i)[1] for i in range(4)])
    full_ids = np.concatenate([ids.numpy(), np.full((1, LAYERS, TOP_K), -1)]).astype(np.int16)
    full_weights = np.concatenate([weights.numpy(), np.full((1, LAYERS, TOP_K), np.nan)]).astype(np.float32)
    stored = []
    for routes in (rr._pack_routed_weights(ids, weights).numpy().astype(np.uint16), vc.CapturedRoutes(full_ids, full_weights)):
        rr.reset_routing_replay()
        monkeypatch.setattr(rr, "_PACKED_TOP_K", TOP_K)
        rr.record_routed_experts([_output(None, routes, tokens[:3], tokens[3:])], pad_token_id = 0)
        store = next(iter(rr._STATE.generations.values()))[0][0]
        stored.append((store[tuple(tokens)], store.weights[tuple(tokens)]))
    rr.reset_routing_replay()
    assert torch.equal(stored[0][0], stored[1][0])
    assert torch.equal(stored[0][1].nan_to_num(-1), stored[1][1].nan_to_num(-1))


def test_without_vllm_nothing_is_installed():
    pytest.importorskip("torch")
    try:
        import vllm.v1.worker.gpu.model_runner  # noqa: F401
    except Exception:
        assert vc.install_rollout_capture() is False
