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

"""Null / numeric per-turn fields (SlimOrca, OpenHermes-2.5 "weight") are ignored, reasoning text is kept; non-text content still raises."""

import pytest
from datasets import Dataset, IterableDataset

from unsloth_zoo.dataset_utils import standardize_data_formats


SLIMORCA_ROWS = [
    {"conversations": [
        {"from": "system", "value": "You are an AI assistant.", "weight": None},
        {"from": "human", "value": "Write an article.", "weight": 0.0},
        {"from": "gpt", "value": "Title: An article.", "weight": 1.0},
    ]},
    {"conversations": [
        {"from": "human", "value": "Every day, a tree drops 7 leaves.", "weight": None},
        {"from": "gpt", "value": "Here's the logic behind this.", "weight": None},
    ]},
]


def test_a_numeric_turn_weight_is_ignored():
    out = standardize_data_formats(Dataset.from_list(SLIMORCA_ROWS))
    assert out[0]["conversations"] == [
        {"role": "system", "content": "You are an AI assistant."},
        {"role": "user", "content": "Write an article."},
        {"role": "assistant", "content": "Title: An article."},
    ]
    assert out[1]["conversations"] == [
        {"role": "user", "content": "Every day, a tree drops 7 leaves."},
        {"role": "assistant", "content": "Here's the logic behind this."},
    ]


def test_an_all_null_extra_field_is_ignored():
    rows = [
        {"conversations": [
            {"from": "human", "value": "hi", "weight": None},
            {"from": "gpt", "value": "yo", "weight": None},
        ]},
    ]
    out = standardize_data_formats(Dataset.from_list(rows))
    assert out[0]["conversations"] == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "yo"},
    ]


def test_non_text_content_still_raises():
    rows = [
        {"conversations": [
            {"from": "human", "value": [{"type": "text", "text": "hi"}]},
            {"from": "gpt", "value": [{"type": "text", "text": "yo"}]},
        ]},
    ]
    with pytest.raises(RuntimeError, match = "Cannot standardize non text datasets"):
        standardize_data_formats(Dataset.from_list(rows))


@pytest.mark.parametrize("key", ["content", "role"])
def test_a_null_role_or_content_column_is_not_dropped(key):
    turn = {"role": "user", "content": "real", "name": "Alice"}
    rows = [{"conversations": [{**turn, key: None}]}] * 10 + [{"conversations": [turn]}]
    with pytest.raises(RuntimeError, match = "Cannot standardize non text datasets"):
        standardize_data_formats(Dataset.from_list(rows), num_proc = 1)


def _reasoning_rows(key, start, role = "from", content = "value"):
    return [{"conversations": [
        {role: "human", content: "Q"},
        {role: "gpt", content: "A", key: f"why {i}" if i >= start else None},
    ]} for i in range(14)]


def _as_stream(dataset):
    return dataset.to_iterable_dataset()


def _as_untyped_stream(dataset):
    # Omits null fields, so the sampled rows do not even name a late field.
    def rows():
        for row in dataset:
            yield {"conversations": [{k: v for k, v in turn.items() if v is not None} for turn in row["conversations"]]}
    return IterableDataset.from_generator(rows)


@pytest.mark.parametrize("load", [lambda dataset: dataset, _as_stream, _as_untyped_stream])
@pytest.mark.parametrize("start", [0, 10])
@pytest.mark.parametrize("key", ["reasoning_content", "reasoning", "thinking"])
def test_reasoning_is_kept_wherever_it_starts(key, start, load):
    data = load(Dataset.from_list(_reasoning_rows(key, start)))
    # The first batches of start = 10 hold no reasoning at all.
    out = list(standardize_data_formats(data, batch_size = 4))
    for i, row in enumerate(out):
        user, assistant = row["conversations"]
        assert (user["role"], user["content"], user.get(key)) == ("user", "Q", None)
        assert (assistant["role"], assistant["content"]) == ("assistant", "A")
        assert assistant.get(key) == (f"why {i}" if i >= start else None)


def test_reasoning_is_kept_by_worker_processes():
    out = standardize_data_formats(
        Dataset.from_list(_reasoning_rows("reasoning_content", 10)), batch_size = 2, num_proc = 2,
    )
    assert [row["conversations"][1]["reasoning_content"] for row in out] == [None] * 10 + [f"why {i}" for i in range(10, 14)]


def test_reasoning_next_to_a_weight_keeps_only_the_reasoning():
    rows = _reasoning_rows("reasoning_content", 10, role = "role", content = "content")
    for row in rows:
        for turn in row["conversations"]: turn["weight"] = 1.0
    out = standardize_data_formats(Dataset.from_list(rows))
    assert out[13]["conversations"][1] == {"role": "assistant", "content": "A", "reasoning_content": "why 13"}


@pytest.mark.parametrize("value", [None, 1, True])
def test_a_reasoning_field_that_is_not_text_is_ignored(value):
    rows = [{"conversations": [
        {"from": "human", "value": "Q", "thinking": value}, {"from": "gpt", "value": "A", "thinking": value},
    ]}]
    out = standardize_data_formats(Dataset.from_list(rows))
    assert out[0]["conversations"] == [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]


def test_a_two_field_format_may_name_its_text_reasoning():
    rows = [{"conversations": [{"speaker": "human", "reasoning": "Q"}, {"speaker": "gpt", "reasoning": "A"}]}]
    out = standardize_data_formats(Dataset.from_list(rows))
    assert out[0]["conversations"] == [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "A"}]


def test_the_vision_path_is_unchanged():
    class Processor:
        image_processor = None
    out = standardize_data_formats(Dataset.from_list(_reasoning_rows("reasoning_content", 10)), tokenizer = Processor())
    assert out[13]["conversations"][1] == {"role": "assistant", "content": [{"type": "text", "text": "A"}]}
