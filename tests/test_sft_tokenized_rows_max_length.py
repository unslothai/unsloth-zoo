# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from types import SimpleNamespace

import pytest
import torch

datasets = pytest.importorskip("datasets")
from unsloth_zoo import dataset_utils as du  # noqa: E402

CAP = 8
LENGTHS = [3, 12, 8, 9, 5]


class _Tokenizer:
    chat_template = None
    bos_token = eos_token = pad_token = "<s>"
    pad_token_id = eos_token_id = 0

    def pad(self, *args, **kwargs): raise NotImplementedError


def _rows(answer = None):
    rows = []
    for i, n in enumerate(LENGTHS):
        row = {"input_ids": [100 * i + j for j in range(1, n + 1)], "attention_mask": [1] * n, "source": f"file{i}"}
        if answer == "labels": row["labels"] = [-100] * (n - 2) + row["input_ids"][-2:]
        if answer == "completion_mask": row["completion_mask"] = [0] * (n - 2) + [1] * 2
        rows.append(row)
    return rows


def _prepare(dataset, cap = CAP, packing = False, **args):
    trainer = SimpleNamespace(completion_only_loss = args.get("completion_only_loss"), data_collator = None)
    args = SimpleNamespace(**{"max_length": cap, "dataset_text_field": "text", "dataset_num_proc": None, **args})
    return du.sft_prepare_dataset(trainer, dataset, _Tokenizer(), args, packing, None, "train")


def _table(rows): return datasets.Dataset.from_list(rows)


KINDS = {
    "table": _table,
    "shuffled": lambda rows: _table(rows[::-1]).select(range(len(rows) - 1, -1, -1)),
    "stream": lambda rows: _table(rows).to_iterable_dataset(),
    "lazy": lambda rows: _table(rows).to_iterable_dataset().map(lambda row: row),
    "generator": lambda rows: datasets.IterableDataset.from_generator(lambda: iter(rows)),
}


def _cut(row, keep_end = False):
    cut = slice(-CAP, None) if keep_end else slice(CAP)
    return {k: v if isinstance(v, str) else v[cut] for k, v in row.items()}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("mode", [None, "keep_start", "keep_end"])
def test_every_kind_of_dataset_is_cut(kind, mode):
    args = {} if mode is None else {"truncation_mode": mode}
    rows = _rows()
    assert list(_prepare(KINDS[kind](rows), **args)) == [_cut(row, mode == "keep_end") for row in rows]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("answer", ["labels", "completion_mask"])
def test_rows_that_lose_their_answer_go(kind, answer):
    rows = _rows(answer)
    names = ("source", "input_ids")
    kept = [[row[k] for k in names] for row in _prepare(KINDS[kind](rows), completion_only_loss = True)]
    assert kept == [[_cut(row)[k] for k in names] for i, row in enumerate(rows) if i != 1]
    kept = _prepare(KINDS[kind](rows), completion_only_loss = True, truncation_mode = "keep_end")
    assert [row["source"] for row in kept] == [row["source"] for row in rows]


@pytest.mark.parametrize("kind", KINDS)
def test_a_completion_mask_that_is_not_used_drops_no_row(kind):
    kept = _prepare(KINDS[kind](_rows("completion_mask")), completion_only_loss = False)
    assert len(list(kept)) == len(LENGTHS)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("applies", [True, False])
def test_masks_beside_labels_count_only_where_trl_applies_them(kind, applies, monkeypatch):
    monkeypatch.setattr(du, "trl_collator_applies_masks", lambda: applies)
    row = {"input_ids": list(range(12)), "labels": list(range(12)), "assistant_masks": [0] * 10 + [1] * 2}
    rows = [row, {**row, "assistant_masks": [1] * 12}]
    assert len(list(_prepare(KINDS[kind](rows)))) == (1 if applies else 2)


def test_nothing_left_to_train_on_is_said():
    row = {"input_ids": list(range(12)), "labels": [-100] * 11 + [1]}
    with pytest.raises(ValueError, match = "max_length = 8"):
        _prepare(_table([row] * 3))


def test_short_rows_are_not_touched():
    data = _table(_rows())
    assert _prepare(data, cap = 12) is data


def test_a_stream_is_not_read_ahead():
    read = []

    def rows():
        for i in range(10_000):
            read.append(i)
            yield {"input_ids": list(range(12)), "labels": list(range(12))}

    prepared = _prepare(datasets.IterableDataset.from_generator(rows))
    assert len(read) < 5
    read.clear()
    assert len(next(iter(prepared))["input_ids"]) == CAP
    assert len(read) == 1


@pytest.mark.parametrize("extra", [{"seq_lengths": [5, 7]}, {"pixel_values": [0.5] * 12}, {"input_features": [0.5]}])
@pytest.mark.parametrize("kind", KINDS)
def test_packed_and_media_rows_stay_whole(kind, extra):
    rows = [{"input_ids": list(range(12)), **extra}]
    assert list(_prepare(KINDS[kind](rows))) == rows


@pytest.mark.parametrize("features", [
    {"input_ids": datasets.Sequence(datasets.Value("int32"), length = 12)},
    {"input_ids": datasets.LargeList(datasets.Value("int64"))} if hasattr(datasets, "LargeList") else None,
])
def test_fixed_and_large_lists(features):
    if features is None: pytest.skip("this datasets has no LargeList")
    data = datasets.Dataset.from_list([{"input_ids": list(range(12))}] * 2, features = datasets.Features(features))
    assert [row["input_ids"] for row in _prepare(data)] == [list(range(CAP))] * 2


def test_missing_values_and_other_lists_stay():
    rows = [{"input_ids": list(range(12)), "token_weights": None, "ids": [1, 2]},
            {"input_ids": list(range(9)), "token_weights": list(range(9)), "ids": [3]}]
    want = [dict(rows[0], input_ids = list(range(CAP))),
            dict(rows[1], input_ids = list(range(CAP)), token_weights = list(range(CAP)))]
    assert list(_prepare(_table(rows))) == want


def test_the_format_stays():
    data = _table(_rows()).with_format("torch", columns = ["input_ids"])
    row = _prepare(data)[1]
    assert list(row) == ["input_ids"] and isinstance(row["input_ids"], torch.Tensor) and len(row["input_ids"]) == CAP


def test_a_stream_that_unsloth_could_not_cut_is_cut_here():
    stream = _table(_rows()).to_iterable_dataset()
    assert list(_prepare(stream, _unsloth_completion_only_loss = False)) == [_cut(row) for row in _rows()]


def test_a_stream_marked_as_cut_is_not_cut_again():
    stream = KINDS["lazy"](_rows())
    stream._unsloth_truncated_to = CAP
    assert _prepare(stream) is stream
    stream._unsloth_truncated_to = CAP + 1
    assert _prepare(stream) is not stream


def test_a_stream_needs_no_look_at_the_vocabulary(monkeypatch):
    from unsloth_zoo import tokenizer_utils as tu
    looked = []
    monkeypatch.setattr(tu, "_get_embedding_modules", lambda model: looked.append(1) or (None, None))
    model = SimpleNamespace(config = SimpleNamespace(_name_or_path = "x"))
    tu.fix_untrained_tokens(model, None, _table(_rows()).to_iterable_dataset())
    assert not looked
    tu.fix_untrained_tokens(model, None, _table(_rows()))
    assert looked
