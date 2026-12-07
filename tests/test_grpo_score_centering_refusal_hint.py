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

"""Score centering's refusal hints must lead to a run it accepts: the env vars a refusal names are applied and the
same decision (engine logprobs mode, kept-set scoring, IS correction / bypass) is replayed."""

import os
import re
import types

import pytest

from unsloth_zoo import score_centering as sc
import unsloth_zoo.rl_replacements as rr
import unsloth_zoo.vllm_utils as vu

ENVS = ("UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS", "UNSLOTH_GRPO_TRUNCATED_SUPPORT", "UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD")


def _trainer():
    args = types.SimpleNamespace(top_k = 20, top_p = 1.0, min_p = None, temperature = 1.0, generation_kwargs = None,
                                 vllm_sampling_params = None, off_policy_mask_threshold = None)
    trainer = types.SimpleNamespace(use_vllm = True, vllm_importance_sampling_correction = True, args = args,
                                    temperature = 1.0)
    trainer.llm = types.SimpleNamespace(llm_engine = types.SimpleNamespace(
        model_config = types.SimpleNamespace(logprobs_mode = "processed_logprobs")))
    return trainer


def _decide(monkeypatch, env):
    """grpo_score_centering_k as the GRPO loss calls it for one colocated-vLLM batch with the IS correction on."""
    for name in ENVS:
        monkeypatch.delenv(name, raising = False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    trainer = _trainer()
    # The generate hook: untruncated logprobs for colocated vLLM with the IS correction unless =0.
    on = os.environ.get("UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS", "1") != "0"
    monkeypatch.setitem(vu.UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS, "on", on)
    monkeypatch.setitem(vu.UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS, "installed", True)
    trainer._unsloth_vllm_untruncated_logprobs = on
    support = rr.grpo_truncated_support_kwargs(trainer)
    bypass = os.environ.get("UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD", "0") == "1"
    warned = []
    from unsloth_zoo.log import logger
    monkeypatch.setattr(logger, "warning", lambda message, *a, **kw: warned.append(message))
    k = rr.grpo_score_centering_k(trainer, {"vllm_importance_sampling_correction": True}, bypass, bool(support))
    return k, warned



@pytest.fixture(autouse = True)
def _setup(monkeypatch):
    monkeypatch.setenv(sc.SCORE_CENTERING_ENV, "32")
    # Kept-set scoring is automatic on NVIDIA CUDA only; fake that platform.
    monkeypatch.setattr(rr, "_grpo_truncated_support_auto_platform", lambda: True, raising = False)


def test_following_the_refusal_hints_turns_score_centering_on(monkeypatch):
    env = {}
    hints = []
    for _ in range(4):
        k, warned = _decide(monkeypatch, env)
        if k:
            break
        assert len(warned) == 1 and "Score centering is off" in warned[0], warned
        named = dict(re.findall(r"(UNSLOTH_[A-Z_]+)=(\d)", warned[0]))
        assert named, warned[0]
        hints.append(warned[0])
        env.update(named)
    assert k == 32, hints
    assert env == {
        "UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS": "0",
        "UNSLOTH_GRPO_TRUNCATED_SUPPORT": "0",
        "UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD": "1",
    }
    # One refusal names everything the run needs.
    assert len(hints) == 1, hints


def test_kept_set_refusal_names_the_kill_switch(monkeypatch):
    k, warned = _decide(monkeypatch, {"UNSLOTH_VLLM_UNTRUNCATED_LOGPROBS": "0", "UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD": "1"})
    assert k == 0
    assert "kept-set scoring is on" in warned[0] and "UNSLOTH_GRPO_TRUNCATED_SUPPORT=0" in warned[0]
    assert "UNSLOTH_GRPO_ROLLOUT_LOGPROBS_AS_OLD" not in warned[0]
