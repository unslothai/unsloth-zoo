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

"""Rows without a target are found from the Arrow masks: same rows as the per-row scan, and a dataset that loses none
keeps its Arrow table as it is (no indices mapping for packing to gather through); CPU-only."""

import random
from types import SimpleNamespace

import pyarrow as pa
import pytest
from datasets import Dataset, concatenate_datasets, load_from_disk

import unsloth_zoo.dataset_utils as dataset_utils
from unsloth_zoo.dataset_utils import sft_prepare_dataset

BOTH = ["assistant_masks", "completion_mask"]


class _Tokenizer:
    pad_token_id = 0
    bos_token = None
    chat_template = None
    def __call__(self, text, **kwargs):
        encode = lambda t: [ord(c) for c in t]
        return {"input_ids": encode(text) if isinstance(text, str) else [encode(t) for t in text]}


def _prepare(dataset, max_length = 8, packing = False, completion_only_loss = True):
    trainer = SimpleNamespace(model = None, completion_only_loss = completion_only_loss, data_collator = None)
    args = SimpleNamespace(
        max_length = max_length, dataset_text_field = "text", remove_unused_columns = True, packing_strategy = "bfd",
        dataset_num_proc = 1, assistant_only_loss = False,
    )
    return sft_prepare_dataset(trainer, dataset, _Tokenizer(), args, packing, None, "train")


def _pairs(n, long_every = 0):
    return [{"prompt": "p" * (20 if long_every and i % long_every == 0 else 1 + i % 5), "completion": "answer"[: 1 + i % 6]} for i in range(n)]


@pytest.fixture(autouse = True)
def _keep_masks(monkeypatch):
    monkeypatch.setattr(dataset_utils, "trl_collator_applies_masks", lambda: True)


@pytest.mark.parametrize("on_disk", [False, True])
def test_nothing_to_drop_leaves_no_indices_mapping(tmp_path, on_disk):
    dataset = Dataset.from_list(_pairs(2500))
    if on_disk:
        dataset.save_to_disk(str(tmp_path / "rows"))
        dataset = load_from_disk(str(tmp_path / "rows"))
    out = _prepare(dataset, max_length = 64)
    assert len(out) == 2500
    assert out._indices is None


@pytest.mark.parametrize("on_disk", [False, True])
def test_rows_truncation_left_without_a_target_are_dropped(tmp_path, on_disk):
    rows = _pairs(2500, long_every = 7)
    dataset = Dataset.from_list(rows)
    if on_disk:
        dataset.save_to_disk(str(tmp_path / "rows"))
        dataset = load_from_disk(str(tmp_path / "rows"))
    out = _prepare(dataset)
    expected = [[ord(c) for c in r["prompt"] + r["completion"]][:8] for r in rows if len(r["prompt"]) < 8]
    assert out["input_ids"][:] == expected
    assert out.format["type"] is None and out._format_columns is None


@pytest.mark.parametrize("columns", [BOTH[:1], BOTH], ids = ["one", "both"])
def test_the_result_keeps_one_fingerprint(columns):
    # A new fingerprint per run would miss the datasets cache in every later map.
    dataset = _typed(_masks(500, 1), pa.list_(pa.int64()))
    first, second = (dataset_utils._drop_rows_without_target(dataset, columns) for _ in range(2))
    assert 0 < len(first) < len(dataset) and first._fingerprint == second._fingerprint


def test_streaming_rows_are_dropped_the_same():
    rows = _pairs(60, long_every = 7)
    streamed = [r["input_ids"] for r in _prepare(Dataset.from_list(rows).to_iterable_dataset())]
    assert streamed == _prepare(Dataset.from_list(rows))["input_ids"][:]


def _expected(dataset, columns):
    keep = []
    for i, row in enumerate(dataset.with_format(None)):
        if len(columns) == 1: hit = any(row[columns[0]])
        else: hit = any(a and c for a, c in zip(row[columns[0]], row[columns[1]]))
        if hit: keep.append(i)
    return keep


def _masks(n, seed, uneven = False):
    rng = random.Random(seed)
    out = {"row": list(range(n)), "assistant_masks": [], "completion_mask": []}
    for _ in range(n):
        width = rng.choice([0, 1, 2, 5, 30])
        for column in BOTH:
            extra = rng.choice([0, 0, 0, 2]) if uneven and column == "completion_mask" else 0
            p = rng.choice([0, 0.1, 0.5])
            out[column].append([int(rng.random() < p) for _ in range(width + extra)])
    return out


def _typed(table, kind):
    return Dataset(pa.table({
        "row": pa.array(table["row"]), **{x: pa.array(table[x], kind) for x in BOTH},
    }))


def _shapes():
    base = _typed(_masks(3000, 0), pa.list_(pa.int64()))
    yield "plain", base
    yield "int8", _typed(_masks(2100, 1), pa.list_(pa.int8()))
    yield "uint8", _typed(_masks(2100, 1), pa.list_(pa.uint8()))
    yield "bool", _typed({**(m := _masks(2100, 2)), **{x: [[bool(t) for t in row] for row in m[x]] for x in BOTH}}, pa.list_(pa.bool_()))
    yield "large_list", _typed(_masks(2100, 3), pa.large_list(pa.int64()))
    yield "null_tokens", _typed({**_masks(4, 4), "row": [0, 1], "assistant_masks": [[None, 1], [None]], "completion_mask": [[1, 1], [1]]}, pa.list_(pa.int64()))
    yield "uneven", _typed(_masks(2100, 5, uneven = True), pa.list_(pa.int64()))
    yield "shuffled", base.shuffle(seed = 3)
    yield "sliced", base.select(range(1501, 2999))
    yield "filtered", base.filter(lambda r: r["row"] % 3 != 0)
    yield "chunked", concatenate_datasets([base.select(range(700)), base.select(range(905, 2000))])
    yield "all_dropped", _typed({"row": [0, 1, 2], "assistant_masks": [[0], [], [0, 0]], "completion_mask": [[0], [], [0, 0]]}, pa.list_(pa.int64()))
    yield "none_dropped", _typed({"row": [0, 1], "assistant_masks": [[1], [0, 1]], "completion_mask": [[1], [0, 1]]}, pa.list_(pa.int64()))
    yield "empty", base.select([])
    yield "numpy", base.with_format("numpy")
    yield "some_columns", base.with_format(None, columns = BOTH)


@pytest.mark.parametrize("columns", [BOTH[:1], BOTH[1:], BOTH], ids = ["assistant", "completion", "both"])
@pytest.mark.parametrize("name,dataset", list(_shapes()), ids = [n for n, _ in _shapes()])
def test_same_rows_as_the_row_by_row_scan(name, dataset, columns):
    keep = _expected(dataset, columns)
    try:
        out = dataset_utils._drop_rows_without_target(dataset, columns)
    except ImportError as error:
        # datasets 3.x numpy formatter imports torchvision.io.VideoReader, gone from new torchvision.
        pytest.skip(reason = f"this datasets build cannot read the {name} format here: {error}")
    assert out.format == dataset.format and out._format_columns == dataset._format_columns
    assert list(out.with_format(None)) == list(dataset.with_format(None).select(keep))
    if len(keep) == len(dataset) and name != "numpy": assert out is dataset
