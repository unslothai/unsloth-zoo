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

import os

__all__ = ["drop_padding", "pads_rows"]


def pads_rows(collator):
    """Whether this collator pads rows of different lengths itself; a user's own collator may only stack them."""
    from transformers import DataCollatorForLanguageModeling, DataCollatorForSeq2Seq
    # Not type(): _LabelsWhereGiven answers with the class it wraps.
    kind = collator.__class__
    if kind is DataCollatorForSeq2Seq: return getattr(collator, "padding", True) in (True, "longest")
    return collator is None or kind is DataCollatorForLanguageModeling or kind.__module__.startswith("trl.")


# Transformers' collators pad these. The masks are Unsloth's and TRL's: they end up in `labels`.
_PADDED_COLUMNS = ("input_ids", "attention_mask", "labels", "token_type_ids", "special_tokens_mask")
_MASK_COLUMNS = ("completion_mask", "assistant_masks")


def _for_collator(dataset, names, collator, completion_only, keeps_columns):
    """Without the masks that nobody reads: Transformers' collators cannot pad them. None if they get another such column."""
    from transformers import DataCollatorForLanguageModeling, DataCollatorForSeq2Seq
    from .dataset_utils import _same_length
    if collator.__class__ not in (DataCollatorForLanguageModeling, DataCollatorForSeq2Seq): return dataset
    read = () if "labels" in names else _MASK_COLUMNS if completion_only else _MASK_COLUMNS[1:]
    if keeps_columns:
        row = next(iter(dataset), None)
        if row and any(_same_length(row.get(name), len(row["input_ids"])) for name in names if name not in _PADDED_COLUMNS + read): return None
    unread = [name for name in _MASK_COLUMNS if name in names and name not in read]
    return dataset.remove_columns(unread) if unread else dataset


class _Padding:
    """Keeps the first end of text that padding wrote. Without a mask, a pad not named like `<pad>` needs two in a row to be padding."""

    def __init__(self, tokenizer):
        self.eos = getattr(tokenizer, "eos_token_id", None)
        self.pad = pad = getattr(tokenizer, "pad_token_id", None)
        self.fills = [token for token in (pad, self.eos) if token is not None]
        if pad == getattr(tokenizer, "unk_token_id", None): self.pad = None
        self.left = pad != getattr(tokenizer, "bos_token_id", None)
        self.only_pads = "pad" in str(getattr(tokenizer, "pad_token", None)).lower()
        self.least = 1 if self.only_pads else 2

    def kept(self, ids, mask, starts, stops):
        import numpy as np
        solid = ids != self.pad if mask is None else mask != 0
        before = np.concatenate([[0], np.cumsum(solid)])
        filled = np.flatnonzero(before[stops] > before[starts])
        begin, end = starts[filled], stops[filled]
        def ends_of(solid):
            places, before = np.flatnonzero(solid), np.concatenate([[0], np.cumsum(solid)])
            return places[before[begin]], places[before[end] - 1]
        def between(first, last):
            edge = np.zeros(len(ids) + 1, np.int64)
            np.add.at(edge, first, 1)
            np.add.at(edge, last + 1, -1)
            return np.cumsum(edge[:-1]) > 0
        first, last = ends_of(solid)
        if mask is None:
            stays_once = None if self.only_pads else self.pad
            first = np.where(first - begin < self.least, begin, first) if self.left else begin
            last = np.where(end - last - 1 < self.least, end - 1, last)
            keep = between(first, last)
        else:
            stays_once = self.eos
            keep = solid
            fills = np.isin(ids, self.fills)
            if not (solid | fills).all():
                # The dataset may have another pad than this tokenizer: one token, repeated up to the edge of the row.
                new = np.ones(len(ids) + 1, bool)
                new[1:-1] = (ids[1:] != ids[:-1]) | (solid[1:] != solid[:-1])
                new[starts] = True
                run = np.cumsum(new[:-1]) - 1
                edges = np.concatenate([run[begin], run[end - 1]])
                repeated = np.isin(run, edges[np.bincount(run)[edges] > 1])
                inside = between(first, last)
                first, last = ends_of(solid | ~(fills | repeated))
                # Another masked word is no padding: the user hid it on purpose, and its label may be trained.
                keep = solid | (between(first, last) & ~(fills & inside))
        if stays_once is not None:
            after = last + 1
            inside = after < end
            after, last = after[inside], last[inside]
            keep[after[(ids[after] == stays_once) & (ids[last] != self.eos)]] = True
        return keep


def _flat(column):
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
    import numpy as np
    return np.where(ids == padding.eos, 1, mask)[keep].astype(mask.dtype)


def _numbers(values):
    if values.null_count or not _is_number(values.type): return None
    return values.to_numpy(zero_copy_only = False)


def _has_padding(table, padding):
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
        if column is None or not np.array_equal(column[2], offsets): continue
        kind, values, _ = column
        # Words or boxes may be as many as the tokens by chance.
        if name not in _PADDED_COLUMNS + _MASK_COLUMNS and not _is_number(values.type): continue
        if name == "attention_mask": values = pa.array(_new_mask(ids, mask, keep, padding)).cast(values.type)
        else: values = values.filter(pa.array(keep))
        offset_type = pa.int64() if kind is pa.LargeListArray else pa.int32()
        table = table.set_column(i, name, kind.from_arrays(pa.array(ends).cast(offset_type), values))
    filled = np.diff(ends) > 0
    return table if filled.all() else table.filter(pa.array(filled))


def _drop_batch(batch, padding):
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
            if name not in _PADDED_COLUMNS + _MASK_COLUMNS and not isinstance(value[0], (bool, int, float)): continue
            column[i] = _new_mask(ids, mask, keep, padding).tolist() if name == "attention_mask" else \
                [token for token, stays in zip(value, keep) if stays]
    if not empty: return batch
    return {name: [value for i, value in enumerate(column) if i not in empty] for name, column in batch.items()}


def _with_any_length(features):
    from dataclasses import replace
    # A fixed width would refuse the shorter rows.
    return type(features)({
        name: replace(feature, length = -1) if getattr(feature, "length", -1) > 0 and hasattr(feature, "feature") else feature
        for name, feature in features.items()
    })


def drop_padding(dataset, processing_class, collator = None, completion_only = True, keeps_columns = False):
    """Removes padding from tokenized rows, which TRL's collator would otherwise train on; UNSLOTH_DROP_ROW_PADDING=0 switches this off."""
    from datasets import Dataset, IterableDataset
    from .dataset_utils import _MEDIA_INPUTS, _iterable_batch_size, _map_to_disk_kwargs, rank_zero_first
    if os.environ.get("UNSLOTH_DROP_ROW_PADDING", "1").strip().lower() in ("0", "false", "off", "no"): return dataset
    if isinstance(dataset, dict):
        made = {name: drop_padding(rows, processing_class, collator, completion_only, keeps_columns) for name, rows in dataset.items()}
        return dataset if all(made[name] is rows for name, rows in dataset.items()) else made
    if not isinstance(dataset, (Dataset, IterableDataset)): return dataset
    names = dataset.column_names or list(next(iter(dataset), {}))
    # `seq_lengths` counts the tokens of packed rows, and pictures or sound belong to fixed places.
    if "input_ids" not in names or "seq_lengths" in names or any(media in name for name in names for media in _MEDIA_INPUTS): return dataset
    given, dataset = dataset, _for_collator(dataset, names, collator, completion_only, keeps_columns)
    if dataset is None: return given
    padding = _Padding(getattr(processing_class, "tokenizer", None) or processing_class)
    if isinstance(dataset, IterableDataset):
        if "attention_mask" not in names: return given
        features = None if dataset.features is None else _with_any_length(dataset.features)
        return dataset.map(
            _drop_batch, batched = True, batch_size = _iterable_batch_size(dataset), fn_kwargs = {"padding": padding}, features = features,
        )
    if dataset._format_type == "custom" or len(dataset) == 0: return given
    with rank_zero_first(dataset):
        # Inside, so that every process meets the others, also when only one of them has padded rows.
        if not _has_padding(dataset.data, padding): return given
        cut = dataset.with_format("arrow").map(
            _drop_table, batched = True, fn_kwargs = {"padding": padding},
            features = _with_any_length(dataset.features),
            desc = "Unsloth: Removing the padding of the rows", **_map_to_disk_kwargs(dataset),
        )
    if len(cut) == 0: raise ValueError("Unsloth: `attention_mask` is 0 for every token of the dataset, so there is nothing to train on.")
    # select() left out the padded rows, or the zeros only hide words inside the text.
    if _count_tokens(cut) == _count_tokens(dataset): return given
    print(
        "Unsloth: Your tokenized rows already have padding. It is removed, so that it is not trained. Batches are padded as needed."
        + (f" {len(dataset) - len(cut):,} rows were only padding." if len(cut) != len(dataset) else "")
    )
    return cut.with_format(
        dataset._format_type, columns = dataset._format_columns,
        output_all_columns = dataset._output_all_columns, **dataset._format_kwargs,
    )
