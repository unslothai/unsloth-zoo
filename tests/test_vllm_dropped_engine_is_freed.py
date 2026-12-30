# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""vLLM freezes the heap when an engine is up: `del model; gc.collect()` must still free it, and a second load too."""

import gc
import weakref
from types import SimpleNamespace

import pytest
from test_vllm_tokenizer_path import _load, engine_tokenizers

from unsloth_zoo import vllm_utils


class Core:
    pass


@pytest.fixture
def cores(monkeypatch, engine_tokenizers):
    """An engine in a reference cycle that freezes the heap once it is up, like vLLM's; and what was alive at each load."""
    engine_tokenizers.failures.clear()
    made, alive_at_load = [], []
    monkeypatch.setattr(vllm_utils, "_LIVE_VLLM_ENGINES", weakref.WeakSet())

    def build(**kwargs):
        alive_at_load.append(sum(ref() is not None for ref in made))
        llm = SimpleNamespace(core = Core())
        llm.core.llm = llm
        model_config = SimpleNamespace(enable_sleep_mode = kwargs.get("enable_sleep_mode", False))
        llm.core.vllm_config = SimpleNamespace(model_config = model_config)
        vllm_utils._LIVE_VLLM_ENGINES.add(llm.core)
        made.append(weakref.ref(llm.core))
        gc.collect()
        gc.freeze()
        return llm
    monkeypatch.setattr("vllm.LLM", build)
    yield SimpleNamespace(made = made, alive_at_load = alive_at_load)
    gc.unfreeze()


def test_del_and_gc_free_the_engine(monkeypatch, cores):
    llm = _load(monkeypatch, "llm")
    assert cores.made[0]() is llm.core
    del llm
    gc.collect()
    assert cores.made[0]() is None


@pytest.mark.parametrize("frozen_again", [False, True])
def test_the_next_load_starts_without_the_dropped_engine(monkeypatch, cores, frozen_again):
    for _ in range(3):
        llm = _load(monkeypatch, "llm")
        if frozen_again: gc.freeze()   # by a trainer, or by the user
        del llm
    assert cores.alive_at_load == [0, 0, 0]


@pytest.mark.parametrize("next_route", ["standby", "llm"])
def test_a_standby_engine_stays_frozen_and_is_not_collected(monkeypatch, cores, next_route):
    llm = _load(monkeypatch, "standby")
    assert gc.get_freeze_count() > 2048   # each sleep and wake collects
    del llm
    llm = _load(monkeypatch, next_route)
    assert cores.alive_at_load == [0, 1]
    assert gc.get_freeze_count() > 2048 and cores.made[0]() is not None


def test_an_engine_still_in_use_stays(monkeypatch, cores):
    first = _load(monkeypatch, "llm")
    second = _load(monkeypatch, "llm")
    assert cores.alive_at_load == [0, 1]
    assert [ref() for ref in cores.made] == [first.core, second.core]


def test_without_an_engine_in_this_process_the_heap_stays_frozen(monkeypatch, engine_tokenizers):
    monkeypatch.setattr(vllm_utils, "_LIVE_VLLM_ENGINES", weakref.WeakSet())
    gc.freeze()
    try:
        _load(monkeypatch, "serve")
        assert gc.get_freeze_count() > 2048   # Python 3.12 always keeps a few hundred objects there
    finally:
        gc.unfreeze()
