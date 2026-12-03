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

"""Score centering guards: multimodal records with the same token ids, and rollout settings that change vLLM's q."""
import types

import pytest
import torch

from unsloth_zoo import score_centering as sc
import unsloth_zoo.rl_replacements as rl
from test_grpo_pad_is_eos_mask import _batch, _env, _loss_mask  # noqa: F401  (_env: autouse fixture)


class _LP:
    def __init__(self, logprob, rank):
        self.logprob, self.rank = logprob, rank


def _output(prompt, completion, V, k, gen, **extra):
    heads = []
    positions = []
    for tok in completion:
        logq = torch.log_softmax(torch.randn(V, generator = gen), -1)
        order = logq.argsort(descending = True).tolist()
        rank = {t: r + 1 for r, t in enumerate(order)}
        d = {tok: _LP(float(logq[tok]), rank[tok])}
        for t in order[:k]:
            d[t] = _LP(float(logq[t]), rank[t])
        positions.append(d)
        heads.append(order[:k])
    comp = types.SimpleNamespace(token_ids = list(completion), logprobs = positions)
    return types.SimpleNamespace(prompt_token_ids = list(prompt), outputs = [comp], **extra), heads


IMAGE = 99
PROMPT = [1, IMAGE, IMAGE, IMAGE, 2]
ANSWER = [7, 3]


def _rows(n):
    return torch.tensor([PROMPT + ANSWER] * n)


class _LLM:
    def __init__(self, outputs):
        self.outputs = outputs

    def generate(self, prompts, sampling_params = None):
        return list(self.outputs)


def test_multimodal_duplicates_with_other_images_are_unmatched():
    # Same text, same image placeholders, other images, same short answer: one key, two different heads.
    sc.reset_score_centering()
    gen = torch.Generator().manual_seed(0)
    k = 4
    (a, head_a), (b, head_b) = _output(PROMPT, ANSWER, 50, k, gen), _output(PROMPT, ANSWER, 50, k, gen)
    assert head_a != head_b
    llm = sc.wrap_vllm_generate_topk(_LLM([a, b]), k)
    image_a, image_b = torch.zeros(2, 3), torch.ones(2, 3)
    llm.generate([{"prompt": "q", "multi_modal_data": {"image": image_a}},
                  {"prompt": "q", "multi_modal_data": {"image": image_b}}],
                 sampling_params = types.SimpleNamespace(logprobs = None))
    ids, _, matched = sc.lookup_rollout_topk(_rows(2), len(ANSWER), k, None)
    # Neither row may take the other image's head: both train with plain IS REINFORCE.
    assert matched.tolist() == [False, False]
    assert (ids == -1).all()
    assert sc.score_centering_stats()["records_ambiguous"] == 1


def test_multimodal_duplicates_across_generate_calls_are_unmatched():
    sc.reset_score_centering()
    gen = torch.Generator().manual_seed(1)
    k = 4
    (a, _), (b, _) = _output(PROMPT, ANSWER, 50, k, gen), _output(PROMPT, ANSWER, 50, k, gen)
    llm = sc.wrap_vllm_generate_topk(_LLM([a]), k)
    params = types.SimpleNamespace(logprobs = None)
    llm.generate([{"prompt": "q", "multi_modal_data": {"image": torch.zeros(2)}}], sampling_params = params)
    llm.outputs = [b]
    llm.generate([{"prompt": "q", "multi_modal_data": {"image": torch.ones(2)}}], sampling_params = params)
    # A third record of either image keeps the key out.
    llm.generate([{"prompt": "q", "multi_modal_data": {"image": torch.zeros(2)}}], sampling_params = params)
    _, _, matched = sc.lookup_rollout_topk(_rows(1), len(ANSWER), k, None)
    assert matched.tolist() == [False]


def test_multimodal_placeholders_without_inputs_are_unmatched():
    # Older vLLM reports multi_modal_placeholders on RequestOutput; with no inputs to compare, never trust a collision.
    sc.reset_score_centering()
    gen = torch.Generator().manual_seed(2)
    k = 4
    placeholders = {"image": [types.SimpleNamespace(offset = 1, length = 3)]}
    (a, _), (b, _) = (_output(PROMPT, ANSWER, 50, k, gen, multi_modal_placeholders = placeholders),
                      _output(PROMPT, ANSWER, 50, k, gen, multi_modal_placeholders = placeholders))
    assert sc.record_rollout_topk([a, b], k) == 0
    _, _, matched = sc.lookup_rollout_topk(_rows(1), len(ANSWER), k, None)
    assert matched.tolist() == [False]


def test_same_image_and_text_only_duplicates_stay_matched():
    sc.reset_score_centering()
    gen = torch.Generator().manual_seed(3)
    k = 4
    (a, _), (b, head_b) = _output(PROMPT, ANSWER, 50, k, gen), _output(PROMPT, ANSWER, 50, k, gen)
    llm = sc.wrap_vllm_generate_topk(_LLM([a, b]), k)
    # The same image as two distinct objects (a dataset decodes each repeat afresh) is one context.
    llm.generate([{"prompt": "q", "multi_modal_data": {"image": torch.arange(6.0)}},
                  {"prompt": "q", "multi_modal_data": {"image": torch.arange(6.0)}}],
                 sampling_params = types.SimpleNamespace(logprobs = None))
    ids, _, matched = sc.lookup_rollout_topk(_rows(2), len(ANSWER), k, None)
    assert matched.tolist() == [True, True]
    assert ids[0, 0].tolist() == head_b[0]
    # Text only: same ids mean the same context.
    sc.reset_score_centering()
    (a, _), (b, _) = _output(PROMPT, ANSWER, 50, k, gen), _output(PROMPT, ANSWER, 50, k, gen)
    llm = sc.wrap_vllm_generate_topk(_LLM([a, b]), k)
    llm.generate(["q", "q"], sampling_params = types.SimpleNamespace(logprobs = None))
    _, _, matched = sc.lookup_rollout_topk(_rows(2), len(ANSWER), k, None)
    assert matched.tolist() == [True, True]
    assert sc.score_centering_stats().get("records_ambiguous", 0) == 0


@pytest.mark.parametrize("setting", [
    dict(repetition_penalty = 1.1),
    dict(presence_penalty = 0.5),
    dict(frequency_penalty = 0.2),
    dict(logit_bias = {5: 2.0}),
    dict(guided_decoding = object()),
    dict(temperature = 0.7),
])
def test_score_centering_refuses_rollouts_that_change_q(monkeypatch, setting):
    monkeypatch.setenv(sc.SCORE_CENTERING_ENV, "32")
    args = types.SimpleNamespace(temperature = 1.0, generation_kwargs = None, vllm_sampling_params = None)
    for key, value in setting.items():
        setattr(args, key, value)
    trainer = types.SimpleNamespace(use_vllm = True, args = args, temperature = 1.0)
    warned = []
    from unsloth_zoo.log import logger
    monkeypatch.setattr(logger, "warning", lambda message, *a, **kw: warned.append(message))
    assert rl.grpo_score_centering_k(trainer, {"vllm_importance_sampling_correction": False}) == 0
    assert len(warned) == 1 and "Score centering is off" in warned[0]
    # Neutral settings still center.
    args = types.SimpleNamespace(temperature = 1.0, repetition_penalty = 1.0, presence_penalty = 0.0,
                                 frequency_penalty = 0.0, logit_bias = None, generation_kwargs = None,
                                 vllm_sampling_params = None)
    trainer = types.SimpleNamespace(use_vllm = True, args = args, temperature = 1.0)
    assert rl.grpo_score_centering_k(trainer, {"vllm_importance_sampling_correction": False}) == 32


def test_grpo_loss_warns_when_centering_is_requested_but_off(monkeypatch):
    # loss_type = "dapo" without vLLM: grpo_score_centering_k never runs, so the loss names why centering is off.
    monkeypatch.setenv(sc.SCORE_CENTERING_ENV, "32")
    warned = []
    from unsloth_zoo.log import logger
    monkeypatch.setattr(logger, "warning", lambda message, *a, **kw: warned.append(message))
    out = []
    _loss_mask(monkeypatch, _batch(0), 0, trainer_out = out)
    off = [m for m in warned if "UNSLOTH_GRPO_SCORE_CENTERING is set" in m]
    assert len(off) == 1 and "'dapo'" in off[0] and "use_vllm = False" in off[0]
    assert out[0]._unsloth_score_centering_off_warned is True
    # Once per trainer.
    warned.clear()
    _loss_mask(monkeypatch, _batch(0), 0, _unsloth_score_centering_off_warned = True)
    assert not [m for m in warned if "SCORE_CENTERING" in m]
    # Not requested: no warning.
    monkeypatch.setenv(sc.SCORE_CENTERING_ENV, "0")
    _loss_mask(monkeypatch, _batch(0), 0)
    assert not [m for m in warned if "SCORE_CENTERING" in m]


def _image(v):
    return {"prompt": "q", "multi_modal_data": {"image": torch.full((2,), float(v))}}


def test_ambiguous_key_does_not_fall_back_to_an_older_rollout():
    # Rollout 1 records two keys once (image X); rollout 2 records both under two other images. Rollout 2's rows
    # must not take rollout 1's heads (another image, an older policy).
    sc.reset_score_centering()
    gen = torch.Generator().manual_seed(3)
    k = 4
    answers = (ANSWER, [8, 3])
    rows = torch.tensor([PROMPT + a for a in answers for _ in range(2)])
    params = types.SimpleNamespace(logprobs = None)
    llm = sc.wrap_vllm_generate_topk(_LLM([_output(PROMPT, a, 50, k, gen)[0] for a in answers]), k)
    llm.generate([_image(0), _image(0)], sampling_params = params)
    assert sc.lookup_rollout_topk(rows, len(ANSWER), k, None)[2].tolist() == [True] * 4
    llm.outputs = [_output(PROMPT, a, 50, k, gen)[0] for a in answers for _ in range(2)]
    llm.generate([_image(1), _image(2), _image(1), _image(2)], sampling_params = params)
    assert sc.lookup_rollout_topk(rows, len(ANSWER), k, None)[2].tolist() == [False] * 4
