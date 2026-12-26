# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import importlib.util
import pathlib

import pytest

pytest.importorskip("msgspec")


def _request_class():
    path = pathlib.Path(__file__).resolve().parents[1] / "unsloth_zoo" / "vllm_lora_request.py"
    spec = importlib.util.spec_from_file_location("_zoo_vllm_lora_request", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LoRARequest


def test_two_generations_of_one_name_stay_distinct_in_a_batch():
    LoRARequest = _request_class()
    old = LoRARequest("policy", 41, "adapters/v1")
    new = LoRARequest("policy", 42, "adapters/v2")
    # vLLM keeps active adapters in a set, loads by lora_int_id.
    active = {old, new, LoRARequest("policy", 41, "adapters/v1")}
    assert old != new
    assert sorted(r.lora_int_id for r in active) == [41, 42]


def test_the_same_request_still_deduplicates_and_distinct_names_stay_apart():
    LoRARequest = _request_class()
    assert LoRARequest("a", 7, "adapters/a") == LoRARequest("a", 7, "adapters/a")
    assert len({LoRARequest("a", 7, "adapters/a"), LoRARequest("a", 7, "adapters/a")}) == 1
    assert len({LoRARequest("a", 7, "adapters/a"), LoRARequest("b", 7, "adapters/a")}) == 2
