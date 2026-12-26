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


def test_the_fields_that_newer_vllm_reads_on_every_request():
    LoRARequest = _request_class()
    for request in (LoRARequest("policy", 41, "adapters/v1"), LoRARequest("policy", 42, lora_tensors = {}, lora_config = {})):
        assert (request.load_inplace, request.is_3d_lora_weight, request.lora_version) == (False, False, None)


def test_every_field_of_the_installed_vllm_is_there():
    request = pytest.importorskip("vllm.lora.request")
    names = getattr(request.LoRARequest, "__struct_fields__", ())
    if request.LoRARequest.__module__ != "vllm.lora.request": pytest.skip("already Unsloth's class")
    assert set(names) <= set(_request_class().__struct_fields__)


def test_the_cache_version_survives_the_way_to_another_process():
    msgspec = pytest.importorskip("msgspec")
    LoRARequest = _request_class()
    sent = LoRARequest("policy", 41, "adapters/v1", lora_config = {}, lora_version = "step-1")
    got = msgspec.msgpack.decode(msgspec.msgpack.encode(sent), type = LoRARequest)
    assert (got.lora_version, got.load_inplace, got.lora_path) == ("step-1", False, "adapters/v1")
