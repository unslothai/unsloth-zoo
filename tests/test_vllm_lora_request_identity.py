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

import importlib.util
import pathlib

import pytest

pytest.importorskip("msgspec")


def _request_class():
    # Load the module from this tree directly so the test never needs vLLM's runtime imports.
    path = pathlib.Path(__file__).resolve().parents[1] / "unsloth_zoo" / "vllm_lora_request.py"
    spec = importlib.util.spec_from_file_location("_zoo_vllm_lora_request", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.LoRARequest


def test_two_generations_of_one_name_stay_distinct_in_a_batch():
    LoRARequest = _request_class()
    old = LoRARequest("policy", 41, "adapters/v1")
    new = LoRARequest("policy", 42, "adapters/v2")
    # vLLM builds a batch's active adapters as a set, then loads each by lora_int_id.
    active = {old, new, LoRARequest("policy", 41, "adapters/v1")}
    assert old != new
    assert sorted(r.lora_int_id for r in active) == [41, 42]


def test_the_same_request_still_deduplicates_and_distinct_names_stay_apart():
    LoRARequest = _request_class()
    assert LoRARequest("a", 7, "adapters/a") == LoRARequest("a", 7, "adapters/a")
    assert len({LoRARequest("a", 7, "adapters/a"), LoRARequest("a", 7, "adapters/a")}) == 1
    assert len({LoRARequest("a", 7, "adapters/a"), LoRARequest("b", 7, "adapters/a")}) == 2
