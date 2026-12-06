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

"""Vectorized sampler-head extraction and the FlatLogprobs request: same heads and same caller-visible logprobs
as the per-position dict walk, entry for entry."""
import itertools
import random
import types
from dataclasses import dataclass, field

import pytest
import torch

from unsloth_zoo import score_centering as sc


@dataclass
class Logprob:
    logprob: float
    rank: int | None = None
    decoded_token: str | None = None


@dataclass
class FlatLogprobs:
    """Same layout and dict view as the engine's FlatLogprobs."""
    start_indices: list = field(default_factory = list)
    end_indices: list = field(default_factory = list)
    token_ids: list = field(default_factory = list)
    logprobs: list = field(default_factory = list)
    ranks: list = field(default_factory = list)
    decoded_tokens: list = field(default_factory = list)

    def append(self, position):
        self.start_indices.append(len(self.logprobs))
        for token_id, lp in (position or {}).items():
            self.token_ids.append(token_id)
            self.logprobs.append(lp.logprob)
            self.ranks.append(lp.rank)
            self.decoded_tokens.append(lp.decoded_token)
        self.end_indices.append(len(self.logprobs))

    def append_fast(self, token_ids, logprobs, ranks, decoded_tokens):
        self.start_indices.append(len(self.logprobs))
        for t, lp, r, d in zip(token_ids, logprobs, ranks, decoded_tokens):
            self.token_ids.append(t)
            self.logprobs.append(lp)
            self.ranks.append(r)
            self.decoded_tokens.append(d)
        self.end_indices.append(len(self.logprobs))

    def __len__(self):
        return len(self.start_indices)

    def __getitem__(self, index):
        return {
            self.token_ids[i]: Logprob(self.logprobs[i], self.ranks[i], self.decoded_tokens[i])
            for i in range(self.start_indices[index], self.end_indices[index])
        }

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


def _append(container, ids, lps, rank, num):
    """The engine's append: sampled token first with its true rank, then the top num with ranks 1..num."""
    ranks = itertools.chain((rank,), range(1, num + 1))
    decoded = [f"t{t}" for t in ids]
    if isinstance(container, FlatLogprobs):
        container.append_fast(ids, lps, ranks, decoded)
    else:
        container.append({t: Logprob(lp, r, d) for t, lp, r, d in zip(ids, lps, ranks, decoded)})


def _positions(rng, T, k, V, num = None):
    num = k if num is None else num
    out = []
    for _ in range(T):
        top = rng.sample(range(V), min(num, V))
        lps = sorted((-abs(rng.gauss(0, 3)) for _ in top), reverse = True)
        if len(lps) > 2 and rng.random() < 0.3:
            lps[1] = lps[0]  # tie
        u = rng.random()
        if u < 0.6 and top:
            r = rng.randrange(len(top))
            sid, slp, rank = top[r], lps[r], (1 if lps[r] == lps[0] else r + 1)
        else:
            sid = rng.randrange(V)
            slp = (lps[-1] if lps else 0.0) - abs(rng.gauss(0, 1))
            rank = rng.choice([k, k + 1, k + 50]) if sid not in top else top.index(sid) + 1
        out.append(([sid] + top, [slp] + lps, rank, sid))
    return out


def _build(positions, num, flat):
    c = FlatLogprobs() if flat else []
    for ids, lps, rank, _ in positions:
        _append(c, ids, lps, rank, num)
    return c


def _bitwise_equal(a, b):
    return (a[2] == b[2] and a[0].dtype == b[0].dtype and a[1].dtype == b[1].dtype and torch.equal(a[0], b[0])
            and torch.equal(a[1].view(torch.int32), b[1].view(torch.int32)))


@pytest.mark.parametrize("seed", range(24))
@pytest.mark.parametrize("flat", [False, True])
def test_completion_head_matches_per_position_walk(seed, flat):
    rng = random.Random(seed)
    k = rng.choice([2, 3, 8, 32])
    V = rng.choice([40, 151936])
    positions = _positions(rng, rng.choice([1, 4, 60]), k, V)
    c = _build(positions, k, flat)
    n_tokens = len(positions) + rng.choice([0, 0, 3])  # more tokens than positions
    if flat:
        c.append(None)  # empty position
        c.append({5: Logprob(-1.0, 1), 6: Logprob(-1.0, 1), 7: Logprob(-2.0, None)})  # rank tie, rank None
        c.append_fast([9, 9, 3], [-0.5, -0.25, -0.1], [1, 3, 2], [None] * 3)  # repeated id: last entry wins
    else:
        c.append(None)
        c.append({})
        c.append({5: Logprob(-1.0, 1), 6: Logprob(-1.0, 1), 7: Logprob(-2.0, None)})
        c.append({4: Logprob(float("-inf"), 1), 2: Logprob(float("nan"), 2)})
    n_tokens += 3
    got = sc._completion_head(c, n_tokens, k)
    ref = sc._completion_head_reference(c, n_tokens, k)
    assert _bitwise_equal(got, ref)


def test_completion_head_falls_back_on_odd_inputs():
    # Negative ids and objects without a rank go through the per-position walk inside record_rollout_topk.
    odd = [{-3: Logprob(-0.1, 1), 4: Logprob(-0.2, 2)}, {1: types.SimpleNamespace(logprob = -0.3)}]
    with pytest.raises(Exception):
        sc._completion_head(odd, 2, 2)
    sc.reset_score_centering()
    out = types.SimpleNamespace(prompt_token_ids = [1], outputs = [types.SimpleNamespace(token_ids = [-3, 1], logprobs = odd)])
    assert sc.record_rollout_topk([out], 2) == 1
    ids, logps = sc._lookup(sc._make_key([1, -3, 1], None), None)
    ref = sc._completion_head_reference(odd, 2, 2)
    assert torch.equal(ids, ref[0]) and torch.equal(logps, ref[1])


def _canon(logprobs):
    if logprobs is None:
        return None
    return (type(logprobs).__name__, [
        None if d is None else [(t, v.logprob, v.rank, v.decoded_token) for t, v in d.items()] for d in logprobs
    ])


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("asked", [0, 1, 3])
def test_cut_flat_matches_dict_cut(seed, asked):
    rng = random.Random(100 + seed)
    k = 4
    positions = _positions(rng, rng.choice([1, 7, 40]), k, rng.choice([30, 151936]))
    token_ids = [p[3] for p in positions]
    flat = _build(positions, k, True)
    flat.append_fast([9, 9, 3], [-0.5, -0.25, -0.1], [None, 7, 2], [None] * 3)  # sampled 9 repeated, rank None
    flat.append_fast([1], [-0.2], [1], ["x"])  # past the last token: passed through
    token_ids = token_ids + [9]
    dict_completion = types.SimpleNamespace(token_ids = list(token_ids), logprobs = list(flat))
    flat_completion = types.SimpleNamespace(token_ids = list(token_ids), logprobs = flat)
    sc._as_requested(dict_completion, asked)
    sc._as_requested(flat_completion, asked)
    assert isinstance(flat_completion.logprobs, list)
    assert _canon(flat_completion.logprobs) == _canon(dict_completion.logprobs)



class _SliceOnly(list):
    """A column that converts on slice reads only, like vLLM's numpy-backed column views."""
    def __getitem__(self, index):
        if not isinstance(index, slice):
            raise AssertionError("per-element column read")
        return list.__getitem__(self, index)


def test_cut_flat_reads_column_slices_only():
    rng = random.Random(7)
    positions = _positions(rng, 20, 4, 151936)
    token_ids = [p[3] for p in positions]
    flat = _build(positions, 4, True)
    expected = types.SimpleNamespace(token_ids = list(token_ids), logprobs = list(flat))
    sc._as_requested(expected, 1)
    for name in ("token_ids", "logprobs", "ranks", "decoded_tokens"):
        setattr(flat, name, _SliceOnly(getattr(flat, name)))
    assert _canon(sc._cut_flat(flat, token_ids, 1)) == _canon(expected.logprobs)


class _Params:
    def __init__(self, logprobs, prompt_logprobs = None, has_flat = True):
        self.logprobs = logprobs
        self.prompt_logprobs = prompt_logprobs
        if has_flat:
            self.flat_logprobs = False


def _engine(data, flat_seen):
    class _LLM:
        def generate(self, prompts, sampling_params = None):
            flat = bool(getattr(sampling_params, "flat_logprobs", False))
            flat_seen.append(flat)
            num = sampling_params.logprobs
            outs = []
            for prompt, positions in data:
                c = FlatLogprobs() if flat else []
                for ids, lps, rank, _ in positions:
                    _append(c, ids[:num + 1], lps[:num + 1], rank, num)
                comp = types.SimpleNamespace(token_ids = [p[3] for p in positions], logprobs = c)
                outs.append(types.SimpleNamespace(prompt_token_ids = list(prompt), outputs = [comp]))
            return outs
    return _LLM()


@pytest.mark.parametrize("asked", [None, 0, 2, 4, 6])
@pytest.mark.parametrize("prompt_logprobs", [None, 1])
@pytest.mark.parametrize("has_flat", [True, False])
def test_wrapper_requests_flat_logprobs_and_returns_dicts(asked, prompt_logprobs, has_flat):
    rng = random.Random(7)
    k = 4
    data = [([1, 2], _positions(rng, 30, k, 151936, num = 8)), ([3], _positions(rng, 5, k, 50, num = 8))]

    def run(flip):
        sc.reset_score_centering()
        seen = []
        llm = sc.wrap_vllm_generate_topk(_engine(data, seen), k)
        params = _Params(asked, prompt_logprobs, has_flat)
        if not flip:
            sc._request_flat_logprobs, saved = (lambda *a: []), sc._request_flat_logprobs
        try:
            outs = llm.generate(["a", "b"], sampling_params = params)
        finally:
            if not flip:
                sc._request_flat_logprobs = saved
        assert params.logprobs == asked
        assert getattr(params, "flat_logprobs", False) is False
        rollout = next(reversed(sc._STATE.rollouts.values()))["raw"]
        return outs, rollout, sc.score_centering_stats(), seen

    outs_ref, raw_ref, stats_ref, seen_ref = run(False)
    outs, raw, stats, seen = run(True)
    assert seen_ref == [False]
    assert seen == [has_flat and prompt_logprobs is None and (asked is None or asked < k)]
    assert stats == stats_ref and raw.keys() == raw_ref.keys()
    for key in raw:
        assert torch.equal(raw[key][0], raw_ref[key][0])
        assert torch.equal(raw[key][1].view(torch.int32), raw_ref[key][1].view(torch.int32))
    for a, b in zip(outs, outs_ref):
        assert _canon(a.outputs[0].logprobs) == _canon(b.outputs[0].logprobs)


def test_wrapper_keeps_callers_own_flat_logprobs():
    rng = random.Random(9)
    k = 4
    data = [([1, 2], _positions(rng, 6, k, 50, num = 8)), ([3], _positions(rng, 4, k, 50, num = 8))]

    class _LLM:
        def generate(self, prompts, sampling_params = None):
            outs = []
            for (prompt, positions), p in zip(data, sampling_params):
                c = FlatLogprobs() if p.flat_logprobs else []
                for ids, lps, rank, _ in positions:
                    _append(c, ids[:p.logprobs + 1], lps[:p.logprobs + 1], rank, p.logprobs)
                comp = types.SimpleNamespace(token_ids = [q[3] for q in positions], logprobs = c)
                outs.append(types.SimpleNamespace(prompt_token_ids = list(prompt), outputs = [comp]))
            return outs

    sc.reset_score_centering()
    ours, callers = _Params(0), _Params(k)
    callers.flat_logprobs = True
    outs = sc.wrap_vllm_generate_topk(_LLM(), k).generate(["a", "b"], sampling_params = [ours, callers])
    assert isinstance(outs[0].outputs[0].logprobs, list)
    assert isinstance(outs[1].outputs[0].logprobs, FlatLogprobs)
    assert ours.flat_logprobs is False and callers.flat_logprobs is True
