# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import unsloth_zoo.routing_replay as rr

LAYERS, TOP_K, EXPERTS = 2, 2, 8
START_ENV = "UNSLOTH_GRPO_ROUTING_REPLAY_PROMPT_START"


class Params:
    """SamplingParams stand-in: the vLLM >= 0.22 field and clone()."""

    def __init__(self, start = 0):
        self.routed_experts_prompt_start = start

    def clone(self):
        return copy.copy(self)


def _routes(n, value):
    base = (np.arange(n)[:, None] + value + np.arange(TOP_K)[None, :]) % EXPERTS
    return np.repeat(base[:, None, :], LAYERS, axis = 1).astype(np.int32)


class FakeLLM:
    """Returns routes for positions [start, len(prompt + completion) - 1) as vLLM does."""

    def __init__(self, completions, offsets):
        self.completions, self.offsets, self.starts, self.rows_returned = completions, offsets, [], 0

    def generate(self, prompts, sampling_params = None, **kwargs):
        outs = []
        for i, prompt in enumerate(prompts):
            ids = list(prompt["prompt_token_ids"])
            p = sampling_params[i] if isinstance(sampling_params, (list, tuple)) else sampling_params
            start = getattr(p, "routed_experts_prompt_start", 0) or 0
            completion = self.completions[tuple(ids)]
            full = _routes(len(ids) + len(completion) - 1, self.offsets[tuple(ids)])
            self.starts.append(start)
            self.rows_returned += full.shape[0] - start
            outs.append(SimpleNamespace(
                prompt_token_ids = ids,
                outputs = [SimpleNamespace(token_ids = list(completion), routed_experts = full[start:])],
            ))
        return outs


P1, C1, T1, C2, T2, C3 = [3, 4, 5], [6, 7, 8], [9, 10], [11, 12], [13], [14, 15]
PROMPT2 = P1 + C1 + T1
PROMPT3 = PROMPT2 + C2 + T2


@pytest.fixture
def replay(monkeypatch):
    monkeypatch.setenv(rr.ROUTING_REPLAY_ENV, "1")
    monkeypatch.setenv(START_ENV, "1")
    rr.reset_routing_replay()
    yield rr
    rr.reset_routing_replay()


def _rollout(params_list = False, forward_between = False):
    llm = FakeLLM({tuple(P1): C1, tuple(PROMPT2): C2, tuple(PROMPT3): C3},
                  {tuple(P1): 0, tuple(PROMPT2): 4, tuple(PROMPT3): 2})
    rr.wrap_vllm_generate(llm)
    for prompt in (P1, PROMPT2, PROMPT3):
        params = [Params()] if params_list else Params()
        llm.generate([{"prompt_token_ids": prompt}], sampling_params = params)
        if forward_between:
            rr._STATE.forwarded_since_record = True
    rows = rr._lookup(tuple(PROMPT3 + C3), exact = True).clone()
    return llm, rows


@pytest.mark.parametrize("params_list", [False, True])
def test_later_turns_skip_the_recorded_prefix_with_identical_routes(replay, monkeypatch, params_list):
    llm, rows = _rollout(params_list)
    # vLLM never forwarded turn 1's last sampled token, so turn 2 skips only 5 rows.
    assert llm.starts == [0, 5, 9]
    assert rr.routing_replay_stats()["prompt_start_rows"] == 14
    rr.reset_routing_replay()
    monkeypatch.setenv(START_ENV, "0")
    full_llm, full_rows = _rollout(params_list)
    assert full_llm.starts == [0, 0, 0]
    assert llm.rows_returned + 14 == full_llm.rows_returned
    assert torch.equal(rows, full_rows)
    rr.reset_routing_replay()
    monkeypatch.delenv(START_ENV)
    default_llm, _ = _rollout(params_list)
    assert default_llm.starts == [0, 0, 0]


def test_dense_layers_do_not_hide_the_recorded_prefix(replay, monkeypatch):
    # vLLM zero-fills a column per decoder layer; dense layers' columns are never written.
    moe_routes = _routes

    def routes(n, value, dense = (0,)):
        full = moe_routes(n, value)
        full[:, list(dense)] = 0
        return full

    monkeypatch.setitem(globals(), "_routes", routes)
    llm, rows = _rollout()
    assert llm.starts == [0, 5, 9]
    assert (rows[:, 0] < 0).all() and (rows[:-1, 1] >= 0).all()
    rr.reset_routing_replay()
    monkeypatch.setenv(START_ENV, "0")
    _, full_rows = _rollout()
    assert torch.equal(rows, full_rows)
    rr.reset_routing_replay()
    monkeypatch.setenv(START_ENV, "1")
    monkeypatch.setitem(globals(), "_routes", lambda n, value: routes(n, value, dense = range(LAYERS)))
    with pytest.raises(RuntimeError, match = "returned no expert choices"):
        _rollout()


def _generate(llm, prompt = P1):
    rr.wrap_vllm_generate(llm)
    return llm.generate([{"prompt_token_ids": prompt}], sampling_params = Params())


def _without_routes(length):
    completion = SimpleNamespace(token_ids = [7] * length, routed_experts = None)
    return SimpleNamespace(generate = lambda *a, **k: [SimpleNamespace(prompt_token_ids = P1, outputs = [completion])])


def test_a_rollout_without_routes_stops(replay, monkeypatch):
    with pytest.raises(RuntimeError, match = "returned no expert choices for any of the 1 completions.*Unset UNSLOTH_GRPO"):
        _generate(_without_routes(3))
    _generate(_without_routes(1))  # its only token is never forwarded

    def broken(*args, **kwargs):
        raise ValueError("moved")

    monkeypatch.setattr(rr, "record_routed_experts", broken)
    with pytest.raises(RuntimeError, match = "could not be recorded .ValueError: moved."):
        _generate(FakeLLM({tuple(P1): C1}, {tuple(P1): 0}))


@pytest.mark.parametrize("trained,stops", [(P1 + C1, False), ([30, 31, 32, 33], True)])
def test_a_rollout_whose_tokens_never_match_stops_before_the_next(replay, trained, stops):
    llm = FakeLLM({tuple(P1): C1}, {tuple(P1): 0})
    _generate(llm)
    with torch.no_grad():
        rr._build_replay(torch.tensor([[40, 41, 42]]), None)  # evaluation: not a training forward
    _generate(llm)
    rr._build_replay(torch.tensor([trained]), None)
    if stops:
        with pytest.raises(RuntimeError, match = "none of the 4 tokens trained since the last rollout"):
            _generate(llm)
    else:
        rr._build_replay(torch.tensor([[40, 41, 42]]), None)  # one chunk without a match is fine
        _generate(llm)


def test_no_start_after_a_training_forward(replay):
    llm, _ = _rollout(forward_between = True)
    assert llm.starts == [0, 0, 0]


def test_caller_starts_and_text_prompts_are_left_alone(replay):
    llm, _ = _rollout()
    calls = []
    inner = SimpleNamespace(generate = lambda *a, **k: calls.append((a, k)) or [])
    rr.wrap_vllm_generate(inner)
    mine = [Params(2)]
    inner.generate([{"prompt_token_ids": PROMPT3}], sampling_params = mine)
    assert calls[-1][1]["sampling_params"] is mine
    text = Params()
    inner.generate(["some text"], text)
    assert calls[-1][0][1] is text and text.routed_experts_prompt_start == 0
    mm = Params()
    inner.generate([{"prompt_token_ids": PROMPT3, "multi_modal_data": {"image": object()}}], mm)
    assert calls[-1][0][1] is mm


def test_truncation_is_left_alone(replay):
    _rollout()
    calls = []
    inner = SimpleNamespace(generate = lambda *a, **k: calls.append((a, k)) or [])
    rr.wrap_vllm_generate(inner)
    tokenized = Params()
    inner.generate([{"prompt_token_ids": PROMPT3}], tokenized,
                   tokenization_kwargs = {"truncate_prompt_tokens": 5, "truncation_side": "left"})
    assert calls[-1][0][1] is tokenized
    truncated = Params()
    truncated.truncate_prompt_tokens = 5
    inner.generate([{"prompt_token_ids": PROMPT3}], sampling_params = [truncated])
    assert calls[-1][1]["sampling_params"][0] is truncated
    plain = Params()
    inner.generate([{"prompt_token_ids": PROMPT3}], sampling_params = plain)
    assert calls[-1][1]["sampling_params"][0].routed_experts_prompt_start > 0


def test_params_without_the_field_are_left_alone(replay):
    _rollout()
    calls = []
    inner = SimpleNamespace(generate = lambda *a, **k: calls.append((a, k)) or [])
    rr.wrap_vllm_generate(inner)
    old = SimpleNamespace(n = 1)
    inner.generate([{"prompt_token_ids": PROMPT3}], sampling_params = old)
    assert calls[-1][1]["sampling_params"] is old


def test_real_sampling_params_clone_keeps_the_others():
    vllm = pytest.importorskip("vllm")
    p = vllm.SamplingParams(temperature = 0.7, max_tokens = 5)
    if not hasattr(p, "routed_experts_prompt_start"):
        pytest.skip(reason = "vLLM < 0.22 has no SamplingParams.routed_experts_prompt_start")
    q = p.clone()
    q.routed_experts_prompt_start = 4
    assert p.routed_experts_prompt_start == 0 and q.routed_experts_prompt_start == 4 and q.max_tokens == 5
