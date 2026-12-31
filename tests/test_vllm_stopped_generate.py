# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""A generate call stopped by Ctrl-C or an error leaves no request in vLLM, so the next call answers only its own."""

import signal
import types

import pytest

from unsloth_zoo import vllm_utils


def _llm(takes_internal, core = True):
    class LLM:
        def __init__(self):
            self.states, self.requests, self.parents, self.told, self.stop = {}, {}, {}, [], None
            scheduler = types.SimpleNamespace(requests = self.requests)
            inner = types.SimpleNamespace(scheduler = scheduler)
            engine_core = types.SimpleNamespace(abort_requests = self.core_abort)
            if core: engine_core.engine_core = inner
            self.llm_engine = types.SimpleNamespace(
                output_processor = types.SimpleNamespace(request_states = self.states, parent_requests = self.parents),
                engine_core = engine_core,
                abort_request = self.new_abort if takes_internal else self.old_abort,
            )

        def core_abort(self, ids):
            for i in ids: self.requests.pop(i, None)

        def old_abort(self, request_ids):
            self.core_abort([i for i in request_ids if self.states.pop(i, None) is not None])

        def new_abort(self, request_ids, internal = False):
            self.told.append(internal)
            self.old_abort(request_ids)

        def generate(self, prompts):
            for p in prompts: self.states[p] = self.requests[p] = "waiting"
            if self.stop is not None: raise self.stop
            done = list(self.states)
            self.states.clear(), self.requests.clear()
            return done

        def chat(self, prompts):
            return self.generate(prompts)

        def beam_search(self, prompts):
            return self.generate(prompts)

    return LLM


@pytest.mark.parametrize("takes_internal", [False, True])
@pytest.mark.parametrize("error", [KeyboardInterrupt, RuntimeError])
@pytest.mark.parametrize("name", ["generate", "chat", "beam_search"])
def test_the_next_call_answers_only_its_own_prompts(takes_internal, error, name):
    LLM = _llm(takes_internal)
    llm, stop = LLM(), error("stopped")
    llm.stop = stop
    with pytest.raises(error): llm.generate(["a", "b"])
    llm.stop = None
    assert llm.generate(["c"]) == ["a", "b", "c"]  # what vLLM alone does

    vllm_utils.patch_vllm_stopped_generate(LLM)
    llm.stop = stop
    with pytest.raises(error) as caught: getattr(llm, name)(["a", "b"])
    assert caught.value is stop and not llm.states and not llm.requests
    assert set(llm.told) <= {True}
    llm.stop = None
    assert getattr(llm, name)(["c"]) == ["c"]


def test_a_request_only_the_engine_core_knows_goes_too():
    LLM = _llm(True)
    def generate(self, prompts):
        self.requests["half added"] = "waiting"
        raise KeyboardInterrupt
    LLM.generate = generate
    vllm_utils.patch_vllm_stopped_generate(LLM)
    llm = LLM()
    with pytest.raises(KeyboardInterrupt): llm.generate([])
    assert not llm.requests


@pytest.mark.parametrize("name", ["generate", "chat"])
def test_requests_the_user_added_before_stay(name):
    LLM = _llm(True)
    vllm_utils.patch_vllm_stopped_generate(LLM)
    llm = LLM()
    llm.states["own"] = llm.requests["own"] = "waiting"
    llm.parents["own parent"] = types.SimpleNamespace(child_requests = {"own"})
    llm.parents["stopped parent"] = types.SimpleNamespace(child_requests = {"a"})
    llm.stop = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt): getattr(llm, name)(["a", "b"])
    assert list(llm.states) == list(llm.requests) == ["own"] and list(llm.parents) == ["own parent"]


def test_a_second_ctrl_c_does_not_cut_the_abort_short():
    LLM = _llm(True)
    vllm_utils.patch_vllm_stopped_generate(LLM)
    llm, stop = LLM(), KeyboardInterrupt("first")
    llm.stop, abort = stop, llm.llm_engine.abort_request
    def interrupted(ids, internal = False):
        signal.raise_signal(signal.SIGINT)
        abort(ids, internal)
    llm.llm_engine.abort_request = interrupted
    handler = signal.getsignal(signal.SIGINT)
    with pytest.raises(KeyboardInterrupt) as caught: llm.generate(["a", "b"])
    assert caught.value is stop and not llm.states and not llm.requests
    assert signal.getsignal(signal.SIGINT) is handler


@pytest.mark.parametrize("deferred", [False, True])
def test_a_forward_without_its_sampling_is_forgotten(deferred):
    LLM = _llm(True)
    vllm_utils.patch_vllm_stopped_generate(LLM)
    llm = LLM()
    runner, core = types.SimpleNamespace(execute_model_state = "forward"), llm.llm_engine.engine_core.engine_core
    core.model_executor = types.SimpleNamespace(driver_worker = types.SimpleNamespace(model_runner = runner))
    if deferred: core.deferred_step = "still needs it"
    llm.stop = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt): llm.generate(["a"])
    assert runner.execute_model_state == ("forward" if deferred else None)


@pytest.mark.parametrize("broken", [False, True])
def test_the_error_of_the_user_stays(broken):
    LLM = _llm(True, core = False)
    vllm_utils.patch_vllm_stopped_generate(LLM)
    llm = LLM()
    llm.stop = KeyboardInterrupt()
    if broken: llm.llm_engine.output_processor = None
    with pytest.raises(KeyboardInterrupt): llm.generate(["a"])


def test_patched_once_per_process():
    LLM = _llm(True)
    vllm_utils.patch_vllm_stopped_generate(LLM)
    first = LLM.generate
    vllm_utils.patch_vllm_stopped_generate(LLM)
    assert LLM.generate is first
