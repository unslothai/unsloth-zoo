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

"""Columns of token ids read through NumPy are the lists PyArrow itself gives."""

import pyarrow as pa
import pytest
from datasets import Dataset
from datasets.formatting import formatting

from unsloth_zoo.temporary_patches import datasets_token_columns as columns

ROWS = [[1, 2, 3], [], [-7], [2**31 - 1, 0], [4, 5]]


def _column(rows, kind):
    return pa.chunked_array([pa.array(rows[:2], kind), pa.array([], kind), pa.array(rows[2:], kind)])


@pytest.mark.parametrize("kind", [
    pa.list_(pa.int32()), pa.list_(pa.int64()), pa.large_list(pa.int64()), pa.list_(pa.uint32()), pa.list_(pa.int8()),
])
def test_equal_to_pyarrow(kind):
    small = kind.value_type == pa.int8()
    unsigned = kind.value_type == pa.uint32()
    rows = [[abs(x) % 100 if small or unsigned else x for x in row] for row in ROWS]
    column = _column(rows, kind)
    for part in (column, column.slice(1, 3), column.slice(3), column.slice(2, 0), column.chunk(2).slice(1)):
        got = columns._to_pylist(part)
        assert got == part.to_pylist()
        assert all(type(value) is int for row in got for value in row)
        assert all(type(row) is list for row in got)


@pytest.mark.parametrize("rows, kind", [
    ([[1, 2], None, [3]], pa.list_(pa.int64())),
    ([[1, None], [3]], pa.list_(pa.int64())),
    ([[0.5], [1.5, 2.0]], pa.list_(pa.float32())),
    ([[[1, 2]], [[3], []]], pa.list_(pa.list_(pa.int64()))),
    ([True, None], pa.bool_()),
    ([1, 2, None], pa.int64()),
    (["a", None], pa.string()),
    ([[1, 2], [3, 4]], pa.list_(pa.int64(), 2)),
])
def test_other_columns_and_missing_values(rows, kind):
    column = pa.chunked_array([pa.array(rows, kind)])
    assert columns._to_pylist(column) == column.to_pylist()
    assert columns._to_pylist(column.slice(1)) == column.slice(1).to_pylist()


def test_datasets_reads_the_same_rows(monkeypatch):
    rows = Dataset.from_dict({"input_ids": ROWS, "text": list("abcde"), "n": [1, 2, None, 4, 5]})
    shuffled = rows.select([4, 0, 3])
    views = [
        lambda d: d[:], lambda d: d[1:3], lambda d: [row for row in d], lambda d: d["input_ids"][:],
        lambda d: d.filter(lambda row: len(row["input_ids"]) > 1).to_dict(),
        lambda d: d.map(lambda batch: {"size": [len(x) for x in batch["input_ids"]]}, batched = True).to_dict(),
    ]
    for name in ("extract_row", "extract_column", "extract_batch", "_unsloth_token_columns"):
        monkeypatch.setattr(
            formatting.PythonArrowExtractor, name, getattr(formatting.PythonArrowExtractor, name, False), raising = False)
    expected = [view(data) for data in (rows, shuffled) for view in views]
    monkeypatch.setattr(pa, "__version__", "24.0.0")
    formatting.PythonArrowExtractor._unsloth_token_columns = False
    calls, inner = [], columns._to_pylist
    monkeypatch.setattr(columns, "_to_pylist", lambda column: calls.append(1) or inner(column))
    assert columns.patch_datasets_token_columns() is True
    assert [view(data) for data in (rows, shuffled) for view in views] == expected
    assert calls and columns.patch_datasets_token_columns() is None
