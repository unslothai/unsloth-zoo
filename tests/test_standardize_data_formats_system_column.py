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

"""A system prompt kept in its own column beside `conversations` has to reach the model, exactly once."""

import pytest
from datasets import Dataset, load_dataset

from unsloth_zoo.dataset_utils import standardize_data_formats

COLUMNS = ("system", "system_prompt", "system_instruction")


def _turns(system = None, **extra):
    turns = [{"from": "human", "value": "Question"}, {"from": "gpt", "value": "Answer"}]
    for turn in turns:
        turn.update((key, None) for key in extra)
    turns[-1].update(extra)
    if system is not None:
        turns.insert(0, {"from": "system", "value": system})
    return turns


def _pairs(row):
    return [(turn["role"], turn["content"]) for turn in row["conversations"]]


PLAIN = [("user", "Question"), ("assistant", "Answer")]


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("column", COLUMNS)
def test_each_row_gets_its_own_system_prompt(column, streaming, capsys):
    """The first text sits after the ten sampled rows and the first batch."""
    cells = [None] * 10 + ["  Reply in Spanish. ", "", "   ", "Reply in French."]
    data = Dataset.from_list([{column: cell, "conversations": _turns()} for cell in cells])
    out = standardize_data_formats(data.to_iterable_dataset() if streaming else data, batch_size = 4)
    said = capsys.readouterr().out
    out = list(out)
    for cell, row in zip(cells, out):
        system = [("system", cell)] if cell and cell.strip() else []
        assert _pairs(row) == system + PLAIN
    assert [row[column] for row in out] == cells
    assert said.count(f"`{column}`") == 1 and "include_system_column = False" in said


def test_opt_out_leaves_the_turns_alone(capsys):
    data = Dataset.from_list([{"system": "Be brief.", "conversations": _turns()}])
    out = standardize_data_formats(data, include_system_column = False)
    assert _pairs(out[0]) == PLAIN
    assert "`system`" not in capsys.readouterr().out


def test_a_system_turn_in_the_conversation_wins():
    rows = [
        {"system": "Column", "conversations": _turns("Inline")},
        {"system": "Column", "conversations": _turns()},
        {"system": "Column", "conversations": _turns() + [{"from": " SYSTEM ", "value": "Late"}]},
    ]
    out = standardize_data_formats(Dataset.from_list(rows))
    assert _pairs(out[0]) == [("system", "Inline")] + PLAIN
    assert _pairs(out[1]) == [("system", "Column")] + PLAIN
    assert _pairs(out[2]) == PLAIN + [("system", "Late")]


def test_the_prompt_is_never_added_twice():
    data = Dataset.from_list([{"system": "Be brief.", "conversations": _turns()}])
    once = standardize_data_formats(data)
    assert _pairs(standardize_data_formats(once)[0]) == [("system", "Be brief.")] + PLAIN

    merged = _turns()
    merged[0]["value"] = "Be brief.\n\nQuestion"
    out = standardize_data_formats(Dataset.from_list([{"system": "Be brief.", "conversations": merged}]))
    assert [role for role, _ in _pairs(out[0])] == ["user", "assistant"]


@pytest.mark.parametrize("cell", [3, True, ["a"], {"text": "a"}])
@pytest.mark.parametrize("streaming", [False, True])
def test_a_column_that_is_not_text_is_ignored(cell, streaming):
    data = Dataset.from_list([{"system": cell, "conversations": _turns()}])
    if streaming:
        data = data.to_iterable_dataset()
    row = next(iter(standardize_data_formats(data)))
    assert _pairs(row) == PLAIN and row["system"] == cell


def test_only_the_first_present_column_is_read():
    row = {"system_prompt": "Second", "system": "First", "conversations": _turns()}
    assert _pairs(standardize_data_formats(Dataset.from_list([row]))[0]) == [("system", "First")] + PLAIN


def test_empty_conversations_stay_empty():
    rows = [{"system": "S", "conversations": _turns()}, {"system": "S", "conversations": []}]
    assert standardize_data_formats(Dataset.from_list(rows))[1]["conversations"] == []


def test_reasoning_stays_on_its_own_turn():
    rows = [{"system": "S", "conversations": _turns(reasoning_content = "Because")}]
    turns = standardize_data_formats(Dataset.from_list(rows))[0]["conversations"]
    assert [turn["role"] for turn in turns] == ["system", "user", "assistant"]
    assert [turn["reasoning_content"] for turn in turns] == [None, None, "Because"]


def test_processors_get_a_text_part():
    class Processor:
        image_processor = None

    data = Dataset.from_list([{"system": "S", "conversations": _turns()}])
    turn = standardize_data_formats(data, tokenizer = Processor())[0]["conversations"][0]
    assert turn == {"role": "system", "content": [{"type": "text", "text": "S"}]}


def test_worker_processes_and_the_disk_cache(tmp_path):
    """Files on disk are the case that maps with workers and reuses cached results."""
    data = Dataset.from_list([{"system": f"S{i}", "conversations": _turns()} for i in range(20)])
    data.to_parquet(str(tmp_path / "data.parquet"))
    data = load_dataset(
        "parquet", data_files = str(tmp_path / "data.parquet"), split = "train", cache_dir = str(tmp_path / "cache"),
    )
    for _ in range(2):
        out = standardize_data_formats(data, num_proc = 2)
        assert [_pairs(row) for row in out] == [[("system", f"S{i}")] + PLAIN for i in range(20)]
        out = standardize_data_formats(data, num_proc = 2, include_system_column = False)
        assert all(_pairs(row) == PLAIN for row in out)


def test_data_without_such_a_column_prints_nothing_new(capsys):
    out = standardize_data_formats(Dataset.from_list([{"id": "a", "conversations": _turns("Inline")}]))
    assert _pairs(out[0]) == [("system", "Inline")] + PLAIN
    assert "system turn" not in capsys.readouterr().out
