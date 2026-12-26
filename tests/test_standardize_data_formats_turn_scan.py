# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import pytest
from datasets import Dataset, Features, Value, concatenate_datasets

import unsloth_zoo.dataset_utils as dataset_utils
from unsloth_zoo.dataset_utils import standardize_data_formats

TEXT = Value("string")
CALL = {"id": TEXT, "type": TEXT, "function": {"name": TEXT, "arguments": TEXT}}
OPENAI = Features({"conversations": [{"role": TEXT, "content": TEXT, "tool_calls": [CALL]}]})
SHAREGPT = Features({"conversations": [{"from": TEXT, "value": TEXT}], "tools": TEXT})


def _openai(call_at = None, rows = 30):
    one = [{"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
    return Dataset.from_list([
        {"conversations": [
            {"role": "user", "content": f"q{i}", "tool_calls": None},
            {"role": "assistant", "content": f"a{i}", "tool_calls": one if i == call_at else None},
        ]} for i in range(rows)
    ], features = OPENAI)


def _sharegpt(call_at = None, rows = 30):
    call = [{"from": "Function_Call ", "value": '{"name": "f", "arguments": {}}'}, {"from": "observation", "value": "1"}]
    return Dataset.from_list([
        {"conversations": [{"from": "human", "value": "observation"}, *(call if i == call_at else []),
                           {"from": "gpt", "value": f"a{i}"}], "tools": "[]"} for i in range(rows)
    ], features = SHAREGPT)


@pytest.fixture
def scans(monkeypatch):
    seen = []
    select = Dataset.select_columns
    monkeypatch.setattr(Dataset, "select_columns", lambda self, names: seen.append(names) or select(self, names))
    return seen


@pytest.mark.parametrize("make", [_openai, _sharegpt])
@pytest.mark.parametrize("call_at", [None, 25])
@pytest.mark.parametrize("view", ["whole", "shuffled", "slice", "joined"])
def test_no_conversation_is_decoded_to_look_for_tool_turns(make, call_at, view, scans):
    dataset = make(call_at)
    if view == "shuffled": dataset = dataset.shuffle(seed = 0) if call_at is None else dataset
    if view == "slice": dataset = dataset.select(range(3, 30))
    if view == "joined": dataset = concatenate_datasets([make(), dataset])
    turns = [turn for row in standardize_data_formats(dataset)["conversations"] for turn in row]
    assert not scans
    assert sum(bool(turn.get("tool_calls")) for turn in turns) == (call_at is not None)


@pytest.mark.parametrize("make", [_openai, _sharegpt])
def test_a_call_in_a_row_that_was_left_out_does_not_count(make):
    kept = [i for i in range(30) if i != 25]
    out = standardize_data_formats(make(25).select(kept))
    plain = standardize_data_formats(make().select(kept))
    assert out.features == plain.features and out.to_list() == plain.to_list()
    assert standardize_data_formats(make(25).select(kept + [25]))[-1]["conversations"][1]["tool_calls"]


def test_a_call_that_was_left_out_does_not_allow_tool_roles():
    rows = _openai(25).to_list()
    rows[0]["conversations"][1]["role"] = "tool"
    dataset = Dataset.from_list(rows, features = OPENAI).select([i for i in range(30) if i != 25])
    with pytest.raises(TypeError, match = "not in aliases"):
        standardize_data_formats(dataset)


def test_null_turns_and_formatted_datasets_keep_the_row_by_row_answer(scans):
    rows = _openai().to_list()
    rows[20]["conversations"][0] = None
    with pytest.raises(AttributeError):
        standardize_data_formats(Dataset.from_list(rows, features = OPENAI))
    assert scans
    scans.clear()
    dataset = _openai(25).with_format("numpy")
    assert dataset_utils._any_turn_in_arrow(dataset, "tool_calls", dataset_utils._any_list) is None
