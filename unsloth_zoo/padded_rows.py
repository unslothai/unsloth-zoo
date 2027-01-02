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

"""SFT rows that were tokenized and padded before training. TRL's collator makes a new attention mask and label for every
token in `input_ids`, so padding that is already there would be read and trained."""

import os

__all__ = ["drop_padding", "pads_rows"]


def pads_rows(collator):
    """Whether this collator pads rows of different lengths itself: one of the user may only stack them."""
    from transformers import DataCollatorForLanguageModeling, DataCollatorForSeq2Seq
    return collator is None or type(collator) in (DataCollatorForLanguageModeling, DataCollatorForSeq2Seq) or \
        type(collator).__module__.startswith("trl.")


class _Padding:
    """Finds the tokens of a row that stay. An end of text that was only written as padding stays once."""

    def __init__(self, tokenizer):
        self.eos = getattr(tokenizer, "eos_token_id", None)
        self.pad = pad = getattr(tokenizer, "pad_token_id", None)
        self.fills = [token for token in (pad, self.eos) if token is not None]
        if pad == getattr(tokenizer, "unk_token_id", None): self.pad = None
        # It can be the first token of the text then.
        self.left = pad != getattr(tokenizer, "bos_token_id", None)
        # Without an attention_mask: <pad> is padding wherever a row starts or ends with it. An end of text or Qwen's
        # <|endoftext|> can end the text itself, so it takes two of them, and the first stays.
        self.only_pads = "pad" in str(getattr(tokenizer, "pad_token", None)).lower()
        self.least = 1 if self.only_pads else 2

    def kept(self, ids, mask, starts, stops):
        """NumPy: which tokens of the rows `ids[start:stop]` stay."""
        import numpy as np
        if mask is not None:
            keep = mask != 0
            stays_once = self.eos
        else:
            keep = ids != self.pad
            stays_once = None if self.only_pads else self.pad
        before = np.concatenate([[0], np.cumsum(keep)])
        filled = np.flatnonzero(before[stops] > before[starts])
        places = np.flatnonzero(keep)
        first, last = places[before[starts[filled]]], places[before[stops[filled]] - 1]
        begin, end = starts[filled], stops[filled]
        if mask is None:
            first = np.where(first - begin < self.least, begin, first) if self.left else begin
            last = np.where(end - last - 1 < self.least, end - 1, last)
        edge = np.zeros(len(ids) + 1, np.int64)
        np.add.at(edge, first, 1)
        np.add.at(edge, last + 1, -1)
        text = np.cumsum(edge[:-1]) > 0
        # A word masked inside the text is no padding: the user hid it on purpose.
        keep = text if mask is None else keep | (text & ~np.isin(ids, self.fills))
        if stays_once is not None:
            after = last + 1
            inside = after < end
            after, last = after[inside], last[inside]
            keep[after[(ids[after] == stays_once) & (ids[last] != self.eos)]] = True
        return keep


def _flat(column):
    """The tokens of a list column and where its rows start and stop, or None for anything else."""
    import numpy as np
    import pyarrow as pa
    if isinstance(column, pa.ChunkedArray):
        column = column.combine_chunks()
        if isinstance(column, pa.ChunkedArray): column = column.chunk(0)
    if pa.types.is_fixed_size_list(column.type): column = column.cast(pa.list_(column.type.value_type))
    if not (pa.types.is_list(column.type) or pa.types.is_large_list(column.type)) or column.null_count: return None
    offsets = np.asarray(column.offsets, np.int64)
    values = column.values.slice(offsets[0], offsets[-1] - offsets[0])
    return type(column), values, offsets - offsets[0]


def _is_number(kind):
    import pyarrow as pa
    return pa.types.is_integer(kind) or pa.types.is_boolean(kind) or pa.types.is_floating(kind)


def _new_mask(ids, mask, keep, padding):
    """A word the user hid stays hidden, the end of text that padding gave the row is read."""
    import numpy as np
    return np.where(ids == padding.eos, 1, mask)[keep].astype(mask.dtype)


def _numbers(values):
    if values.null_count or not _is_number(values.type): return None
    return values.to_numpy(zero_copy_only = False)


def _has_padding(table, padding):
    """Reads the attention_mask up to the first 0; without one, one or two tokens at each end of a row."""
    import pyarrow.compute as pc
    if "attention_mask" in table.column_names:
        for batch in table.select(["attention_mask"]).to_batches(max_chunksize = 1000):
            flat = _flat(batch.column(0))
            if flat is None or not _is_number(flat[1].type): return False
            if pc.min(flat[1]).as_py() == 0: return True
        return False
    if padding.pad is None: return False
    for batch in table.select(["input_ids"]).to_batches(max_chunksize = 1000):
        flat = _flat(batch.column(0))
        ids = None if flat is None else _numbers(flat[1])
        if ids is None: return False
        starts, stops = flat[2][:-1], flat[2][1:]
        long = stops - starts >= padding.least
        starts, stops = starts[long], stops[long]
        for ends, step in ((starts, 1), (stops - 1, -1)) if padding.left else ((stops - 1, -1),):
            ends = ends[ids[ends] == padding.pad]
            if padding.least == 2: ends = ends[ids[ends + step] == padding.pad]
            if len(ends): return True
    return False


def _count_tokens(dataset):
    import pyarrow.compute as pc
    lengths = pc.list_value_length(dataset.data.column("input_ids"))
    if dataset._indices is not None: lengths = lengths.take(dataset._indices.column(0))
    return pc.sum(lengths).as_py()


def _drop_table(table, padding):
    import numpy as np
    import pyarrow as pa
    flat = _flat(table.column("input_ids"))
    ids = None if flat is None else _numbers(flat[1])
    if ids is None: return table
    offsets, mask = flat[2], None
    if "attention_mask" in table.column_names:
        seen = _flat(table.column("attention_mask"))
        mask = None if seen is None or not np.array_equal(seen[2], offsets) else _numbers(seen[1])
        if mask is None: return table
    keep = padding.kept(ids, mask, offsets[:-1], offsets[1:])
    if keep.all(): return table
    ends = np.concatenate([[0], np.cumsum(keep)])[offsets]
    for i, name in enumerate(table.column_names):
        column = _flat(table.column(i))
        # Only a column with one entry for each token is cut with the tokens.
        if column is None or not np.array_equal(column[2], offsets): continue
        kind, values, _ = column
        if name == "attention_mask": values = pa.array(_new_mask(ids, mask, keep, padding)).cast(values.type)
        else: values = values.filter(pa.array(keep))
        offset_type = pa.int64() if kind is pa.LargeListArray else pa.int32()
        table = table.set_column(i, name, kind.from_arrays(pa.array(ends).cast(offset_type), values))
    filled = np.diff(ends) > 0
    return table if filled.all() else table.filter(pa.array(filled))


def _drop_batch(batch, padding):
    """The same for the rows of a stream, which have no Arrow table."""
    import numpy as np
    from .dataset_utils import _same_length
    batch = {name: list(batch[name]) for name in batch}
    empty = set()
    for i, (ids, mask) in enumerate(zip(batch["input_ids"], batch["attention_mask"])):
        try:
            ids, mask = np.asarray(ids), np.asarray(mask)
        except ValueError:
            continue
        if ids.ndim != 1 or ids.shape != mask.shape or not len(ids) or ids.dtype == object or mask.dtype == object or mask.all(): continue
        keep = padding.kept(ids, mask, np.array([0]), np.array([len(ids)]))
        if not keep.any(): empty.add(i)
        for name, column in batch.items():
            value = column[i]
            if not _same_length(value, len(ids)): continue
            if hasattr(value, "tolist"): value = value.tolist()
            column[i] = _new_mask(ids, mask, keep, padding).tolist() if name == "attention_mask" else \
                [token for token, stays in zip(value, keep) if stays]
    if not empty: return batch
    return {name: [value for i, value in enumerate(column) if i not in empty] for name, column in batch.items()}


def _with_any_length(features):
    from dataclasses import replace
    length = getattr(features.get("input_ids"), "length", -1)
    # A fixed width would refuse the shorter rows.
    return type(features)({
        name: replace(feature, length = -1) if length > 0 and getattr(feature, "length", -1) == length else feature
        for name, feature in features.items()
    })


def drop_padding(dataset, processing_class):
    """Removes the padding of rows that are already tokenized: what `attention_mask` hides at their start and end, and hidden
    padding or end of text tokens between. Rows without that column only lose what is surely padding at their start and end.
    UNSLOTH_DROP_ROW_PADDING=0 switches this off."""
    from datasets import Dataset, IterableDataset
    from .dataset_utils import _MEDIA_INPUTS, _iterable_batch_size, _map_to_disk_kwargs, rank_zero_first
    if os.environ.get("UNSLOTH_DROP_ROW_PADDING", "1").strip().lower() in ("0", "false", "off", "no"): return dataset
    if isinstance(dataset, dict):
        made = {name: drop_padding(rows, processing_class) for name, rows in dataset.items()}
        return dataset if all(made[name] is rows for name, rows in dataset.items()) else made
    if not isinstance(dataset, (Dataset, IterableDataset)): return dataset
    names = dataset.column_names or list(next(iter(dataset), {}))
    # `seq_lengths` counts the tokens of packed rows, and pictures or sound belong to fixed places.
    if "input_ids" not in names or "seq_lengths" in names or any(media in name for name in names for media in _MEDIA_INPUTS): return dataset
    padding = _Padding(getattr(processing_class, "tokenizer", None) or processing_class)
    if isinstance(dataset, IterableDataset):
        if "attention_mask" not in names: return dataset
        features = None if dataset.features is None else _with_any_length(dataset.features)
        return dataset.map(
            _drop_batch, batched = True, batch_size = _iterable_batch_size(dataset), fn_kwargs = {"padding": padding}, features = features,
        )
    if dataset._format_type == "custom" or len(dataset) == 0: return dataset
    with rank_zero_first(dataset):
        # Inside, so that every process meets the others, also when only one of them has padded rows.
        if not _has_padding(dataset.data, padding): return dataset
        cut = dataset.with_format("arrow").map(
            _drop_table, batched = True, fn_kwargs = {"padding": padding},
            features = _with_any_length(dataset.features),
            desc = "Unsloth: Removing the padding of the rows", **_map_to_disk_kwargs(dataset),
        )
    if len(cut) == 0: raise ValueError("Unsloth: `attention_mask` is 0 for every token of the dataset, so there is nothing to train on.")
    # The padding was only in rows that select() left out, or only words are hidden.
    if _count_tokens(cut) == _count_tokens(dataset): return dataset
    print(
        "Unsloth: Your tokenized rows already have padding. It is removed, so that it is not trained. Batches are padded as needed."
        + (f" {len(dataset) - len(cut):,} rows were only padding." if len(cut) != len(dataset) else "")
    )
    return cut.with_format(
        dataset._format_type, columns = dataset._format_columns,
        output_all_columns = dataset._output_all_columns, **dataset._format_kwargs,
    )
