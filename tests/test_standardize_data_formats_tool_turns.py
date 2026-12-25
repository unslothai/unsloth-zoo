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

"""ShareGPT function_call / observation turns become tool calls and results; OpenAI turns keep theirs."""

import json

import pytest
from datasets import Dataset, Features, IterableDataset, Value

from unsloth_zoo.dataset_utils import standardize_data_formats

PLAIN = [{"from": "human", "value": "hi"}, {"from": "gpt", "value": "hello"}]
ARGUMENTS = {"city": "Paris", "options": {"language": None}}


def _call(name = "weather", arguments = ARGUMENTS):
    return {"name": name, "arguments": arguments}


def _rows(calls, results, before = 0, tools = True):
    turns = [
        PLAIN[0],
        {"from": "function_call", "value": calls if isinstance(calls, str) else json.dumps(calls)},
        *({"from": "observation", "value": result} for result in results),
        PLAIN[1],
    ]
    data = {"conversations": [PLAIN] * before + [turns]}
    if tools:
        data["tools"] = ["[]"] * (before + 1)
    return Dataset.from_dict(data)


class _Processor:
    image_processor = None


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("processor", [None, _Processor()], ids = ["text", "processor"])
def test_the_first_call_may_come_after_the_first_batch(processor, streaming):
    data = _rows(_call(), ["18 degrees"], before = 12)
    data = data.to_iterable_dataset() if streaming else data
    rows = list(standardize_data_formats(data, processor, batch_size = 4))
    assert len(rows) == 13 and [turn["role"] for turn in rows[0]["conversations"]] == ["user", "assistant"]
    user, call, result, answer = rows[-1]["conversations"]
    assert [turn["role"] for turn in (user, call, result, answer)] == ["user", "assistant", "tool", "assistant"]
    wrap = (lambda text: [{"type": "text", "text": text}]) if processor else (lambda text: text)
    assert [turn["content"] for turn in (user, call, result, answer)] == [
        wrap(text) for text in ("hi", "", "18 degrees", "hello")
    ]
    (tool_call,) = call["tool_calls"]
    assert tool_call["type"] == "function" and tool_call["function"]["name"] == "weather"
    assert json.loads(tool_call["function"]["arguments"]) == ARGUMENTS
    assert result["tool_call_id"] == tool_call["id"] and len(tool_call["id"]) == 9


def test_several_calls_are_linked_in_order_or_not_at_all():
    calls = [_call("a", {"x": 1}), _call("b", '{"y": 2}')]
    turns = standardize_data_formats(_rows(calls, ["A", "B"]))[0]["conversations"]
    ids = [call["id"] for call in turns[1]["tool_calls"]]
    assert len(set(ids)) == 2 and [turn["tool_call_id"] for turn in turns[2:4]] == ids
    assert [json.loads(call["function"]["arguments"]) for call in turns[1]["tool_calls"]] == [{"x": 1}, {"y": 2}]
    turns = standardize_data_formats(_rows(calls, ["A and B"]))[0]["conversations"]
    assert turns[2]["role"] == "tool" and turns[2]["tool_call_id"] is None


@pytest.mark.parametrize("text", [
    "[", "[]", "{}", "3", '{"name": ""}', '{"name": "f", "arguments": "[1]"}', '{"name": "f", "arguments": [1]}',
    '{"name": "f", "parameters": {"x": 1}}',
])
def test_a_broken_call_is_named(text):
    with pytest.raises(ValueError, match = "function_call"):
        standardize_data_formats(_rows(text, ["ok"]))


@pytest.mark.parametrize("text", ['{"name": "f"}', '{"name": "f", "arguments": null}'])
def test_a_call_without_arguments_gets_an_empty_object(text):
    call = standardize_data_formats(_rows(text, ["ok"]))[0]["conversations"][1]["tool_calls"][0]
    assert call["function"] == {"name": "f", "arguments": "{}"}


@pytest.mark.parametrize("streaming", [False, True])
def test_a_null_tool_calls_column_is_plain_data(streaming):
    text = Value("string")
    call = {"id": text, "type": text, "function": {"name": text, "arguments": text}}
    features = Features({"conversations": [{"role": text, "content": text, "tool_calls": [call]}]})
    plain = [{"role": role, "content": "hi", "tool_calls": None} for role in ("user", "assistant")]
    data = Dataset.from_list([{"conversations": plain}] * 12, features = features)
    out = standardize_data_formats(data.to_iterable_dataset() if streaming else data, _Processor())
    assert all(set(turn) == {"role", "content"} for row in out for turn in row["conversations"])
    result = {"role": "tool", "content": "18", "tool_calls": None}
    data = Dataset.from_list([{"conversations": [*plain, result]}], features = features)
    with pytest.raises(TypeError, match = "not in aliases"):
        standardize_data_formats(data.to_iterable_dataset() if streaming else data)


@pytest.mark.parametrize("streaming", [False, True])
def test_tool_calls_as_text_are_refused(streaming):
    turns = [{"role": "assistant", "content": "", "tool_calls": '[{"name": "f"}]'}]
    data = Dataset.from_dict({"conversations": [turns]})
    with pytest.raises(RuntimeError, match = "Cannot standardize"):
        list(standardize_data_formats(data.to_iterable_dataset() if streaming else data))


def test_results_without_a_call_are_refused():
    """Gemma 4's template would leave such a result out."""
    turns = [*PLAIN, {"from": "tool", "value": "18"}, {"from": "gpt", "value": "It is warm."}]
    with pytest.raises(TypeError, match = "'tool'"):
        standardize_data_formats(Dataset.from_dict({"conversations": [turns]}))
    turns[2]["from"] = "observation"
    with pytest.raises(ValueError, match = "no `function_call` turn before it: '18'"):
        standardize_data_formats(Dataset.from_dict({"conversations": [turns]}))


@pytest.mark.parametrize("source", ["map", "stream", "stream_without_features"])
def test_openai_calls_after_the_sample_are_kept(source):
    call = {"id": "call00001", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Paris"}'}}
    plain = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]
    result = {"role": "tool", "content": "18", "tool_call_id": "call00001"}
    turns = [plain[0], {"role": "assistant", "content": None, "tool_calls": [call]}, result]
    lonely = [*plain, {"role": "tool", "content": "18"}]

    def run(last):
        rows = [{"conversations": c} for c in [plain] * 12 + [turns, last]]
        if source == "stream_without_features":
            data = IterableDataset.from_generator(lambda: iter(rows))
        else:
            data = Dataset.from_list(rows)
            data = data.to_iterable_dataset() if source == "stream" else data
        return list(standardize_data_formats(data))[12]["conversations"]

    kept = [{key: value for key, value in turn.items() if value is not None} for turn in run(plain)]
    assert kept == [plain[0], {**turns[1], "content": ""}, result]
    with pytest.raises(ValueError, match = "no `tool_calls` turn before it: '18'"):
        run(lonely)


def test_aliases_of_the_caller_win_and_plain_data_gets_no_new_fields():
    out = standardize_data_formats(
        _rows(_call(), ["18"]),
        aliases_for_user = ["human", "observation"],
        aliases_for_assistant = ["gpt", "function_call"],
    )[0]["conversations"]
    assert [turn["role"] for turn in out] == ["user", "assistant", "user", "assistant"]
    assert all(set(turn) == {"role", "content"} for turn in out)
    plain = Dataset.from_dict({"conversations": [PLAIN] * 12, "tools": ["[]"] * 12})
    assert all(set(turn) == {"role", "content"} for turn in standardize_data_formats(plain)[0]["conversations"])
    with pytest.raises(TypeError, match = "Tool turns first appear after the sampled rows"):
        standardize_data_formats(_rows(_call(), ["18"], before = 12, tools = False))
