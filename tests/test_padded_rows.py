# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from types import SimpleNamespace

import pytest

datasets = pytest.importorskip("datasets")
from transformers import DataCollatorForLanguageModeling, DataCollatorForSeq2Seq  # noqa: E402
from unsloth_zoo import dataset_utils as du  # noqa: E402
from unsloth_zoo.padded_rows import drop_padding, pads_rows  # noqa: E402

EOS, PAD = 2, 0
WIDTH = 9
TEXTS = [[11, 12, 13, EOS], [21, 22, 23, 24, 25, EOS], [31, 32, 33, 34, 35, 36, 37, 38, EOS]]


def _tokenizer(pad = PAD, pad_token = "<pad>"):
    return SimpleNamespace(pad_token_id = pad, pad_token = pad_token, eos_token_id = EOS, bos_token_id = 1, unk_token_id = 3, pad = None)


def _padded(texts = TEXTS, pad = PAD, left = False, mask = True, labels = False):
    rows = []
    for text in texts:
        fill = WIDTH - len(text)
        def wide(tokens, value, fill = fill): return [value] * fill + tokens if left else tokens + [value] * fill
        row = {"input_ids": wide(text, pad), "source": f"file{text[0]}", "parts": [1, 2]}
        if mask: row["attention_mask"] = wide([1] * len(text), 0)
        if labels: row["labels"] = wide([-100] + text[1:], pad)
        rows.append(row)
    return rows


def _table(rows): return datasets.Dataset.from_list(rows)


def _fixed(rows):
    from datasets import Sequence, Value
    table = _table(rows)
    features = table.features.copy()
    for name in ("input_ids", "attention_mask", "labels"):
        if name in features: features[name] = Sequence(Value("int64"), length = WIDTH)
    return table.cast(features)


KINDS = {
    "table": _table,
    "fixed": _fixed,
    "picked": lambda rows: _table(rows[::-1]).select(range(len(rows) - 1, -1, -1)),
    "joined": lambda rows: datasets.concatenate_datasets([_table(rows[:1]), _table(rows[1:])]),
    "stream": lambda rows: _table(rows).to_iterable_dataset(),
    "lazy": lambda rows: _table(rows).to_iterable_dataset().map(lambda row: row),
    "generator": lambda rows: datasets.IterableDataset.from_generator(lambda: iter(rows)),
}


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("left", [False, True])
@pytest.mark.parametrize("pad", [PAD, EOS])
def test_only_the_text_stays(kind, left, pad):
    rows = list(drop_padding(KINDS[kind](_padded(pad = pad, left = left, labels = True)), _tokenizer(pad)))
    assert [row["input_ids"] for row in rows] == TEXTS
    assert [row["labels"] for row in rows] == [[-100] + text[1:] for text in TEXTS]
    assert [row["attention_mask"] for row in rows] == [[1] * len(text) for text in TEXTS]
    assert [(row["source"], row["parts"]) for row in rows] == [(f"file{text[0]}", [1, 2]) for text in TEXTS]


@pytest.mark.parametrize("kind", KINDS)
def test_a_text_without_an_end_keeps_the_first_end_that_padding_gave_it(kind):
    texts = [[11, 12], [21, 22, 23, EOS]]
    rows = list(drop_padding(KINDS[kind](_padded(texts, pad = EOS)), _tokenizer(EOS)))
    assert [row["input_ids"] for row in rows] == [[11, 12, EOS], [21, 22, 23, EOS]]
    assert [row["attention_mask"] for row in rows] == [[1] * 3, [1] * 4]
    rows = list(drop_padding(KINDS[kind](_padded(texts, pad = EOS, left = True)), _tokenizer(EOS)))
    assert [row["input_ids"] for row in rows] == texts


@pytest.mark.parametrize("kind", KINDS)
def test_rows_without_padding_are_not_touched(kind):
    rows = [{"input_ids": text, "attention_mask": [1] * len(text), "labels": text} for text in TEXTS]
    if kind == "fixed": rows = [{name: value[:1] * WIDTH for name, value in row.items()} for row in rows]
    dataset = KINDS[kind](rows)
    after = drop_padding(dataset, _tokenizer())
    assert list(after) == rows
    if isinstance(dataset, datasets.Dataset): assert after is dataset


@pytest.mark.parametrize("kind", ["table", "fixed", "picked", "joined"])
@pytest.mark.parametrize("left", [False, True])
def test_without_a_mask_only_a_sure_padding_token_goes(kind, left):
    def after(texts, pad, name):
        dataset = KINDS[kind](_padded(texts, pad = pad, left = left, mask = False))
        made = drop_padding(dataset, _tokenizer(pad, name))
        return None if made is dataset else made["input_ids"][:]

    short = [*TEXTS, [*range(40, 47), EOS]]
    assert after(short, PAD, "<pad>") == short
    assert after(TEXTS, PAD, "<|endoftext|>") == TEXTS
    assert after([TEXTS[2], short[3]], PAD, "<|endoftext|>") is None
    assert after([[11, 12]], PAD, "<|endoftext|>") == ([[11, 12]] if left else [[11, 12, PAD]])
    assert after(TEXTS, EOS, "</s>") == TEXTS
    assert after([[11, 12]], EOS, "</s>") == ([[11, 12]] if left else [[11, 12, EOS]])
    assert after(TEXTS, 3, "<unk>") is None
    assert after(TEXTS, 1, "<s>") == (None if left else TEXTS)


def test_masks_of_every_type_and_padding_inside_a_row():
    for kind in ("bool", "int8", "int32", "int64", "float32"):
        rows = datasets.Dataset.from_list([{"input_ids": [5, PAD, 7, 8, PAD], "attention_mask": [1, 0, 1, 1, 0]}])
        rows = rows.cast_column("attention_mask", datasets.Sequence(datasets.Value(kind)))
        after = drop_padding(rows, _tokenizer())
        assert after["input_ids"][:] == [[5, 7, 8]] and after["attention_mask"][:] == [[1, 1, 1]]
        assert after.features["attention_mask"] == rows.features["attention_mask"]


@pytest.mark.parametrize("kind", KINDS)
def test_a_word_hidden_on_purpose_stays_hidden(kind):
    hidden = {"input_ids": [5, 6, 7, 8, EOS, PAD, PAD, PAD, PAD], "attention_mask": [1, 0, 1, 1, 1, 0, 0, 0, 0]}
    hidden["labels"] = hidden["input_ids"]
    padded = _padded([TEXTS[0], [11, 12]], pad = EOS, labels = True)
    padded = [{name: row[name] for name in hidden} for row in padded]
    rows = list(drop_padding(KINDS[kind]([hidden, *padded]), _tokenizer()))
    assert [row["input_ids"] for row in rows] == [[5, 6, 7, 8, EOS], TEXTS[0], [11, 12, EOS]]
    assert [row["attention_mask"] for row in rows] == [[1, 0, 1, 1, 1], [1] * 4, [1] * 3]
    assert rows[0]["labels"] == [5, 6, 7, 8, EOS]


@pytest.mark.parametrize("kind", ["table", "fixed", "picked", "joined"])
def test_only_hidden_words_change_nothing(kind, capsys):
    row = {"input_ids": [5, 6, *range(10, 10 + WIDTH - 2)], "attention_mask": [1, 0] + [1] * (WIDTH - 2)}
    dataset = KINDS[kind]([row, row])
    assert drop_padding(dataset, _tokenizer()) is dataset and "padding" not in capsys.readouterr().out


@pytest.mark.parametrize("mask", [True, False])
def test_padding_only_in_rows_that_were_not_selected(mask, capsys):
    dataset = _table(_padded(mask = mask)).select([2, 2])
    assert dataset._indices is not None
    assert drop_padding(dataset, _tokenizer()) is dataset and "padding" not in capsys.readouterr().out
    assert drop_padding(_table(_padded(mask = mask)).select([2, 0]), _tokenizer())["input_ids"][:] == [TEXTS[2], TEXTS[0]]


@pytest.mark.parametrize("kind", ["torch", "numpy"])
def test_a_stream_with_a_format(kind):
    if kind == "torch": pytest.importorskip("torch")
    rows = [{**row, "number": 1} for row in _padded(labels = True)]
    rows = list(drop_padding(_table(rows).to_iterable_dataset().with_format(kind), _tokenizer()))
    assert [[int(token) for token in row["input_ids"]] for row in rows] == TEXTS
    assert [[int(token) for token in row["labels"]] for row in rows] == [[-100] + text[1:] for text in TEXTS]


@pytest.mark.parametrize("change", ["same", "picked", "shuffled", "joined", "torch", "numpy"])
@pytest.mark.parametrize("mask", [True, False])
def test_a_clean_set_keeps_its_fingerprint(change, mask):
    dataset = _table([{"input_ids": text, **({"attention_mask": [1] * len(text)} if mask else {})} for text in TEXTS])
    if change == "picked": dataset = dataset.select([2, 0])
    if change == "shuffled": dataset = dataset.shuffle(seed = 1)
    if change == "joined": dataset = datasets.concatenate_datasets([dataset, dataset.shuffle(seed = 1)])
    if change in ("torch", "numpy"): dataset = dataset.with_format(change)
    fingerprint = dataset._fingerprint
    assert drop_padding(dataset, _tokenizer()) is dataset and dataset._fingerprint == fingerprint


@pytest.mark.parametrize("kind", ["table", "stream"])
def test_a_row_that_is_only_padding_goes(kind):
    rows = _padded()
    rows.insert(1, {**rows[0], "attention_mask": [0] * WIDTH})
    assert [row["input_ids"] for row in drop_padding(KINDS[kind](rows), _tokenizer())] == TEXTS
    with pytest.raises(ValueError, match = "nothing to train on"):
        drop_padding(_table([{"input_ids": [5, 6], "attention_mask": [0, 0]}]), _tokenizer())


def test_what_is_left_alone(monkeypatch):
    rows = _padded()
    for dataset in (
        rows, None, _table([{"text": "a"}]), _table([{**row, "seq_lengths": [4, 5]} for row in rows]),
        _table([{**row, "pixel_values": [0.5]} for row in rows]), _table([{**row, "attention_mask": [1, 0]} for row in rows]),
        _table([{**row, "attention_mask": [[1, 0]] * WIDTH} for row in rows]), _table(rows).with_transform(lambda batch: batch),
    ):
        after = drop_padding(dataset, _tokenizer())
        assert after is dataset or after["input_ids"][:] == dataset["input_ids"][:]
    monkeypatch.setenv("UNSLOTH_DROP_ROW_PADDING", "0")
    dataset = _table(rows)
    assert drop_padding(dataset, _tokenizer()) is dataset


def test_several_sets_and_the_format_of_the_user():
    clean = _table([{"input_ids": [5], "attention_mask": [1]}])
    padded = _table(_padded()).with_format("torch", columns = ["input_ids"])
    after = drop_padding({"a": padded, "b": clean}, _tokenizer())
    assert after["b"] is clean and after["a"].format["type"] == "torch" and after["a"].format["columns"] == ["input_ids"]
    assert [row["input_ids"].tolist() for row in after["a"]] == TEXTS
    both = {"b": clean}
    assert drop_padding(both, _tokenizer()) is both


def test_a_set_for_evaluate_follows_the_collator_of_the_trainer():
    class Stacks(DataCollatorForSeq2Seq): pass

    args = SimpleNamespace(max_length = 64, dataset_text_field = "text", dataset_num_proc = None)
    def prepared(**own):
        trainer = SimpleNamespace(completion_only_loss = None, **own)
        return du.sft_prepare_dataset(trainer, _table(_padded(labels = True)), _tokenizer(), args, False, None, "eval")["input_ids"][:]

    assert prepared(data_collator = DataCollatorForSeq2Seq(None)) == TEXTS
    wide = [row["input_ids"] for row in _padded()]
    assert prepared(data_collator = Stacks(None)) == wide and prepared() == wide
    assert pads_rows(None) and not pads_rows(Stacks(None))
    given = du._LabelsWhereGiven(DataCollatorForLanguageModeling(_tokenizer(), mlm = False), DataCollatorForSeq2Seq(None))
    assert pads_rows(given) and not pads_rows(du._LabelsWhereGiven(Stacks(None), DataCollatorForSeq2Seq(None)))
    assert prepared(data_collator = given) == TEXTS


@pytest.mark.parametrize("padding, pads", [(True, True), ("longest", True), (False, False), ("do_not_pad", False), ("max_length", False)])
def test_a_collator_that_does_not_pad_keeps_the_width(padding, pads):
    assert pads_rows(DataCollatorForSeq2Seq(None, padding = padding)) is pads


def _real(rows): return [{name: row[name] for name in ("input_ids", "attention_mask", "labels") if name in row} for row in rows]


@pytest.mark.parametrize("kind", KINDS)
def test_masked_words_at_the_ends_keep_their_labels(kind):
    def row(ids, mask, labels = None): return {"input_ids": ids + [PAD] * (WIDTH - len(ids)), "attention_mask": mask + [0] * (WIDTH - len(mask)),
                                               "labels": (labels or ids) + [-100] * (WIDTH - len(ids))}
    hidden = [row([11, 12, 13, 14], [0, 1, 1, 0], [-100, 12, 13, 14]), row([21, 22, EOS, 23], [1, 1, 0, 0]), row([31, 32, EOS], [1, 1, 0])]
    rows = _real(drop_padding(KINDS[kind](hidden), _tokenizer()))
    assert rows == [
        {"input_ids": [11, 12, 13, 14], "attention_mask": [0, 1, 1, 0], "labels": [-100, 12, 13, 14]},
        {"input_ids": [21, 22, EOS, 23], "attention_mask": [1, 1, 1, 0], "labels": [21, 22, EOS, 23]},
        {"input_ids": [31, 32, EOS], "attention_mask": [1, 1, 1], "labels": [31, 32, EOS]},
    ]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("left", [False, True])
def test_the_pad_of_another_tokenizer_goes(kind, left):
    texts = [text for text in TEXTS if len(text) != WIDTH - 1]
    rows = _real(drop_padding(KINDS[kind](_padded(texts, pad = 99, left = left, labels = True)), _tokenizer()))
    assert [row["input_ids"] for row in rows] == texts


@pytest.mark.parametrize("fixed", [("labels",), ("attention_mask",), ("labels", "attention_mask"), ("weights",), ("vector",)])
def test_one_column_of_a_fixed_width(fixed):
    rows = [{**row, "weights": [0.5] * WIDTH, "vector": [1.0, 2.0]} for row in _padded(labels = True)]
    clean = [{name: value[:1] * WIDTH if name != "vector" and isinstance(value, list) else value for name, value in row.items()} for row in rows]
    for row in clean: row["attention_mask"] = [1] * WIDTH
    dataset = _table(rows + clean * 400)
    for name in fixed:
        feature = dataset.features[name].feature
        dataset = dataset.cast_column(name, datasets.Sequence(feature, length = 2 if name == "vector" else WIDTH))
    after = drop_padding(dataset, _tokenizer())
    assert after["input_ids"][:3] == TEXTS and [len(row) for row in after["weights"][:3]] == [len(text) for text in TEXTS]
    assert len(after) == len(dataset) and after[3]["weights"] == [0.5] * WIDTH and after["vector"][:] == [[1.0, 2.0]] * len(after)


@pytest.mark.parametrize("kind", ["table", "stream", "lazy"])
def test_a_list_that_is_as_long_by_chance_stays(kind):
    tags, boxes = list("abcdefghi"), [[1, 2]] * WIDTH
    rows = list(drop_padding(KINDS[kind]([{**row, "tags": tags, "boxes": boxes} for row in _padded()]), _tokenizer()))
    assert [(row["input_ids"], row["tags"], row["boxes"]) for row in rows] == [(text, tags, boxes) for text in TEXTS]


@pytest.mark.parametrize("kind", ["table", "stream", "generator"])
@pytest.mark.parametrize("make", [lambda: DataCollatorForSeq2Seq(None), lambda: DataCollatorForLanguageModeling(_tokenizer(), mlm = False)])
def test_what_the_collator_of_transformers_cannot_pad(kind, make):
    def left(labels, *settings, collator = None, **more):
        rows = [{**row, "completion_mask": row["attention_mask"], "assistant_masks": row["attention_mask"], **more} for row in _padded(labels = labels)]
        made = list(drop_padding(KINDS[kind](rows), _tokenizer(), collator or make(), *settings))
        return [row["input_ids"] for row in made] == TEXTS, {"completion_mask", "assistant_masks"} & set(made[0])
    both = {"completion_mask", "assistant_masks"}
    assert left(False, True) == (True, both) and left(False, False) == (True, {"assistant_masks"}) and left(True, True) == (True, set())
    # With `remove_unused_columns = False` the collator gets every column.
    assert left(True, True, True) == (False, both) and left(False, True, True) == (True, both)
    assert left(False, True, True, weights = [0.5] * WIDTH) == (False, both)
    class Other: pass
    assert left(True, False, True, collator = Other(), weights = [0.5] * WIDTH) == (True, both)


def test_an_empty_set_with_every_column_kept():
    empty = _table([{**row, "completion_mask": row["attention_mask"]} for row in _padded(labels = True)]).select([])
    assert drop_padding(empty, _tokenizer(), DataCollatorForSeq2Seq(None), False, True) is empty


def test_a_packed_set_for_evaluate_without_its_unused_mask(monkeypatch):
    packed = []
    monkeypatch.setattr(du, "pack_dataset", lambda rows, *_: packed.append(rows) or rows, raising = False)
    monkeypatch.setattr(du, "_pack_cache_lookup", lambda *_: (None, None))
    args = SimpleNamespace(max_length = 64, dataset_text_field = "text", dataset_num_proc = None)
    trainer = SimpleNamespace(completion_only_loss = False, data_collator = DataCollatorForSeq2Seq(None))
    rows = _table([{**row, "completion_mask": row["attention_mask"]} for row in _padded()])
    du.sft_prepare_dataset(trainer, rows, _tokenizer(), args, True, None, "eval")
    assert packed[0]["input_ids"][:] == TEXTS and packed[0]["labels"][:] == TEXTS and "completion_mask" not in packed[0].column_names
