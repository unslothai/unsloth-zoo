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

"""Token id columns become Python lists through NumPy: PyArrow before 26 builds them one value at a time, 12x slower."""

__all__ = ["patch_datasets_token_columns"]

from .common import TEMPORARY_PATCHES


def _to_pylist(column):
    """`column.to_pylist()`, the same lists of ints."""
    import pyarrow as pa

    kind = column.type
    if not (pa.types.is_list(kind) or pa.types.is_large_list(kind)) or not pa.types.is_integer(kind.value_type):
        return column.to_pylist()
    rows = []
    for chunk in getattr(column, "chunks", None) or [column]:
        if len(chunk) == 0:
            continue
        offsets = None if chunk.null_count else chunk.offsets.to_numpy()
        values = None if offsets is None else chunk.values.slice(offsets[0], offsets[-1] - offsets[0])
        if values is None or values.null_count:
            rows += chunk.to_pylist()
            continue
        values, offsets = values.to_numpy().tolist(), (offsets - offsets[0]).tolist()
        rows += [values[start:end] for start, end in zip(offsets, offsets[1:])]
    return rows


def patch_datasets_token_columns():
    """Every map, filter and row read of `datasets` goes through these three methods."""
    try:
        import pyarrow as pa
        from datasets.formatting import formatting
        extractor = formatting.PythonArrowExtractor
        unnest = formatting._unnest
        if int(pa.__version__.split(".")[0]) >= 26 or getattr(extractor, "_unsloth_token_columns", False):
            return
    except Exception:
        return

    def extract_batch(self, pa_table):
        return {name: _to_pylist(column) for name, column in zip(pa_table.column_names, pa_table.columns)}

    extractor.extract_batch = extract_batch
    extractor.extract_row = lambda self, pa_table: unnest(extract_batch(self, pa_table))
    extractor.extract_column = lambda self, pa_table: _to_pylist(pa_table.column(0))
    extractor._unsloth_token_columns = True
    return True


TEMPORARY_PATCHES.append(patch_datasets_token_columns)
