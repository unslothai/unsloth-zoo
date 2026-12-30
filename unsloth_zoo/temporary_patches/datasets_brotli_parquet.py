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

# PyArrow before 26.0.1 bundles the old Brotli decoder. A notebook keeps its PyArrow, so refuse Brotli Parquet there.

import functools
import re
from concurrent.futures import ThreadPoolExecutor

from .common import TEMPORARY_PATCHES

__all__ = ["patch_datasets_brotli_parquet"]

_FIXED = (26, 0, 1)
# Same mark as Unsloth Studio's own guard, so a file is checked once.
_GUARD_FLAG = "_unsloth_brotli_guard"
_THREADS = 8


def _has_old_decoder(version):
    return tuple(int(part) for part in re.findall(r"\d+", str(version))[:3]) < _FIXED


def _check_metadata(metadata):
    # Any column of any row group may name its own codec.
    columns = range(metadata.num_columns)
    for index in range(metadata.num_row_groups):
        column = metadata.row_group(index).column
        for position in columns:
            if column(position).compression == "BROTLI":
                raise ValueError(
                    "Unsloth: this Parquet file uses Brotli compression, which the installed PyArrow cannot read "
                    "safely. Run `pip install -U pyarrow` (26.0.1 or newer) and restart, or save the file with "
                    "Snappy or ZSTD compression."
                )


def _check_fragments(fragments):
    for fragment in fragments:
        _check_metadata(fragment.metadata)


def patch_datasets_brotli_parquet():
    try:
        import pyarrow
        if not _has_old_decoder(pyarrow.__version__):
            return
        import pyarrow.dataset
        import pyarrow.parquet
    except Exception:
        return

    parquet_file = pyarrow.parquet.ParquetFile
    original_init = parquet_file.__init__
    if not getattr(original_init, _GUARD_FLAG, False):
        @functools.wraps(original_init)
        def __init__(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            try:
                _check_metadata(self.metadata)
            except BaseException:
                self.close()
                raise

        setattr(__init__, _GUARD_FLAG, True)
        parquet_file.__init__ = __init__

    # A path, folder or list gets its fragments in C++, past make_fragment.
    parquet_dataset = pyarrow.parquet.ParquetDataset
    original_read = parquet_dataset.read
    if not getattr(original_read, _GUARD_FLAG, False):
        @functools.wraps(original_read)
        def read(self, *args, **kwargs):
            # The fragments keep their footers for the read, and the filter skips whole files as the read does.
            fragments = list(self._dataset.get_fragments(filter = self._filter_expression))
            if len(fragments) < 4 * _THREADS:
                _check_fragments(fragments)
            else:
                with ThreadPoolExecutor(_THREADS) as pool:
                    list(pool.map(_check_fragments, (fragments[i::_THREADS] for i in range(_THREADS))))
            return original_read(self, *args, **kwargs)

        setattr(read, _GUARD_FLAG, True)
        parquet_dataset.read = read

    original_format = getattr(pyarrow.dataset, "ParquetFileFormat", None)
    if original_format is not None and not getattr(original_format, _GUARD_FLAG, False):
        class ParquetFileFormat(original_format):
            def make_fragment(self, *args, **kwargs):
                fragment = super().make_fragment(*args, **kwargs)
                _check_metadata(fragment.metadata)
                return fragment

        setattr(ParquetFileFormat, _GUARD_FLAG, True)
        pyarrow.dataset.ParquetFileFormat = ParquetFileFormat


TEMPORARY_PATCHES.append(patch_datasets_brotli_parquet)
