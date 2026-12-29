# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The source is copied into the compiled trainer, so it must import its helpers."""

import ast
import builtins
import inspect
import json
import re
import textwrap
from types import SimpleNamespace
from typing import Any, Callable, Optional, Union

import pytest
from datasets import Dataset, IterableDataset

import unsloth_zoo.dataset_utils as dataset_utils


def _source_tree():
    return ast.parse(textwrap.dedent(inspect.getsource(dataset_utils.sft_prepare_dataset)))


def test_every_dataset_utils_helper_it_calls_is_imported_inside():
    fn = _source_tree().body[0]
    bound = {a.arg for a in ast.walk(fn) if isinstance(a, ast.arg)}
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            bound.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update((a.asname or a.name).split(".")[0] for a in node.names)
    loaded = {n.id for n in ast.walk(fn) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    # Also imported by the compiled trainer module itself.
    provided = {"Dataset", "IterableDataset", "Any", "Callable", "Optional", "Union", "ConstantLengthDataset"}
    helpers = {
        name for name, value in vars(dataset_utils).items()
        if callable(value) and getattr(value, "__module__", None) == dataset_utils.__name__
    }
    missing = sorted((loaded - bound - provided - set(dir(builtins))) & helpers)
    assert missing == [], missing


class _Tokenizer:
    pad_token_id = 0
    bos_token = None
    eos_token = "</s>"
    chat_template = None

    def __call__(self, text, **kwargs):
        if isinstance(text, list):
            # As Hugging Face's fast tokenizers.
            if not text: raise IndexError("list index out of range")
            return {"input_ids": [[ord(c) % 50 + 1 for c in t] for t in text]}
        return {"input_ids": [ord(c) % 50 + 1 for c in text]}


def test_streaming_text_dataset_tokenizes_from_the_compiled_copy():
    namespace = {
        "Dataset": Dataset, "IterableDataset": IterableDataset,
        "Any": Any, "Callable": Callable, "Optional": Optional, "Union": Union,
        "pack_dataset": None,
    }
    exec(compile(_source_tree(), "<UnslothSFTTrainer>", "exec"), namespace)
    rows = [{"text": "hello world"}, {"text": "streaming"}]
    dataset = Dataset.from_list(rows).to_iterable_dataset()
    trainer = SimpleNamespace(model = None, completion_only_loss = None, data_collator = None)
    args = SimpleNamespace(
        max_length = 64, dataset_text_field = "text", remove_unused_columns = True,
        packing = False, packing_strategy = "bfd", dataset_kwargs = {},
    )
    out = namespace["sft_prepare_dataset"](trainer, dataset, _Tokenizer(), args, False, None, "train")
    got = [row["input_ids"] for row in out]
    assert got == [_Tokenizer()(r["text"] + _Tokenizer.eos_token)["input_ids"] for r in rows]


def _chat_rows():
    return [
        {
            "conversations": [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
            "text": f"User: {q} Assistant: {a}",
        }
        for q, a in (("2+2?", "4"), ("3+3?", "6"))
    ]


def _prepared_ids(dataset, formatting_func, num_proc = 1, **config):
    trainer = SimpleNamespace(model = None, completion_only_loss = None, data_collator = None)
    args = SimpleNamespace(**{"max_length": 64, "dataset_text_field": "text", "dataset_num_proc": num_proc, **config})
    out = dataset_utils.sft_prepare_dataset(
        trainer, dataset, _Tokenizer(), args, False, formatting_func, "train"
    )
    return [row["input_ids"] for row in out]


def _ids(texts):
    return [_Tokenizer()(t + _Tokenizer.eos_token)["input_ids"] for t in texts]


def _render(conversation):
    user, answer = conversation
    return f"User: {user['content']} Assistant: [{answer['content']}]"


def _pop_row(row):
    answer = row["conversations"].pop()
    return [_render(row["conversations"] + [answer])]


def _qa_batch(rows):
    # The CodeForces notebook: on one row it walks the letters of the question.
    return [f"Q: {rows['q'][i]} A: {rows['a'][i]}" for i in range(len(rows["q"]))]


@pytest.mark.parametrize(
    "formatter",
    [
        lambda row: _render(row["conversations"]),
        lambda row: [_render(row["conversations"])],
        _pop_row,
        lambda rows: [_render(c) for c in rows["conversations"]],
    ],
    ids = ["row", "row_list", "row_in_place", "batch"],
)
@pytest.mark.parametrize("kind", ["text", "no_text", "stream"])
def test_the_formatter_wins_over_a_text_column(formatter, kind):
    dataset = Dataset.from_list(_chat_rows())
    if kind == "no_text":
        dataset = dataset.remove_columns("text")
    elif kind == "stream":
        dataset = dataset.to_iterable_dataset()
    assert _prepared_ids(dataset, formatter) == _ids(_render(r["conversations"]) for r in _chat_rows())


@pytest.mark.parametrize("num_proc", [1, 2])
@pytest.mark.parametrize("text", [True, False])
@pytest.mark.parametrize("short", ["a", "longer than the question"])
@pytest.mark.parametrize(
    "formatter",
    [_qa_batch, lambda row: f"Q: {row['q']} A: {row['a']}", lambda row: [f"Q: {row['q']} A: {row['a']}"]],
    ids = ["batch", "row", "row_list"],
)
def test_letters_and_lists_of_one_are_not_taken_for_rows(formatter, short, text, num_proc):
    rows = [{"n": 1, "q": f"see [1] {i}", "a": short, **({"text": "old"} if text else {})} for i in range(5)]
    want = _ids(f"Q: {r['q']} A: {r['a']}" for r in rows)
    assert _prepared_ids(Dataset.from_list(rows), formatter, num_proc) == want


def test_a_one_letter_row_is_still_a_batch():
    rows = [{"n": 1, "q": "x", "a": "y", "text": "old"}, {"n": 2, "q": "two", "a": "z", "text": "old"}]
    assert _prepared_ids(Dataset.from_list(rows), _qa_batch) == _ids(["Q: x A: y", "Q: two A: z"])


@pytest.mark.parametrize("change", [str.lower, lambda t: re.sub(r"[^\w\s]", "", t)])
@pytest.mark.parametrize("text", [True, False])
def test_a_row_list_whose_text_is_changed_is_still_per_row(change, text):
    rows = [{"q": f"It's {i}?", "a": "YES", **({"text": "old"} if text else {})} for i in range(3)]
    formatter = lambda row: [change(f"Q: {row['q']} A: {row['a']}")]
    assert _prepared_ids(Dataset.from_list(rows), formatter) == _ids(change(f"Q: {r['q']} A: YES") for r in rows)


@pytest.mark.parametrize("formatter", [lambda row: [f"Q: {row['q'][:5]}"], lambda row: [f"Q: {row['answers'][0]}"]])
def test_a_row_list_with_a_part_of_a_field_is_still_per_row(formatter):
    rows = [
        {"q": "HELLO there", "answers": ["HELLO", "no"], "text": "old"},
        {"q": "WORLD", "answers": ["WORLD", "never"], "text": "old"},
    ]
    assert _prepared_ids(Dataset.from_list(rows), formatter) == _ids(["Q: HELLO", "Q: WORLD"])


@pytest.mark.parametrize("indent", [None, 2])
@pytest.mark.parametrize("first", ["one", ""])
def test_a_row_list_of_json_is_still_per_row(first, indent):
    rows = [{"n": i, "q": q, "tags": ["a", "[b]"]} for i, q in enumerate((first, "two", "three"))]
    dump = lambda row: json.dumps(row, indent = indent)
    formatter = lambda row: [dump(row)] if row["q"] else []
    assert _prepared_ids(Dataset.from_list(rows), formatter) == _ids(dump(r) for r in rows if r["q"])


@pytest.mark.parametrize("sep", ["", " ", "\n"])
def test_a_batch_of_one_column_joined_to_one_text(sep):
    rows = [{"q": q} for q in ("a [1]", "two")]
    assert _prepared_ids(Dataset.from_list(rows), lambda rows: [sep.join(rows["q"])]) == _ids([f"a [1]{sep}two"])


@pytest.mark.parametrize("checked", [True, False])
def test_a_batch_joined_to_one_text_stays_one_text(checked):
    rows = [{"q": q, "a": a} for q, a in (("one", "[1]"), ("two", "[2]"))]
    join = lambda rows: ["\n".join(f"{q} {a}" for q, a in zip(rows["q"], rows["a"]))]
    formatter = (lambda rows: join(rows) if isinstance(rows["q"], list) else []) if checked else join
    assert _prepared_ids(Dataset.from_list(rows), formatter) == _ids(["one [1]\ntwo [2]"])


@pytest.mark.parametrize("dropped", [1, 120, 1500])
@pytest.mark.parametrize(
    "formatter",
    [
        lambda rows: [f"Q: {q}" for q in rows["q"] if q],
        lambda row: [f"Q: {row['q'].strip()}"] if row["q"].strip() else [],
        lambda row: [f"Q: {row['q']}"] if row["q"] else [],
    ],
    ids = ["batch", "row", "row_no_error_on_a_batch"],
)
def test_a_formatter_may_drop_the_first_rows(formatter, dropped):
    rows = [{"q": q, "text": "old"} for q in [""] * dropped + ["two", "three"]]
    assert _prepared_ids(Dataset.from_list(rows), formatter) == _ids(["Q: two", "Q: three"])


@pytest.mark.parametrize("kept", [2, 300])
@pytest.mark.parametrize("dropped", [1, 120])
def test_a_row_function_that_skips_a_batch_is_still_per_row(dropped, kept):
    rows = [{"q": q, "text": "old"} for q in [""] * dropped + [f"two {i}" for i in range(kept)]]
    formatter = lambda row: [f"Q: {row['q']}"] if isinstance(row["q"], str) and row["q"] else []
    assert _prepared_ids(Dataset.from_list(rows), formatter) == _ids(f"Q: two {i}" for i in range(kept))


def _map_function(rows):
    return {"text": [_render(c) for c in rows["conversations"]]}


@pytest.mark.parametrize(
    "formatter, reason",
    [
        (_map_function, "returned `dict` for a batch"),
        (lambda rows: {"text": rows["text"]}, "returned `dict` for one row"),
        (lambda row: row["no_such_column"], "raised KeyError('no_such_column') for one row"),
        (lambda rows: [t + 1 for t in rows["text"]], "raised TypeError("),
    ],
)
def test_without_text_from_the_formatter_the_text_column_is_used(formatter, reason, capsys):
    assert _prepared_ids(Dataset.from_list(_chat_rows()), formatter) == _ids(r["text"] for r in _chat_rows())
    told = capsys.readouterr().out
    assert "`formatting_func` is ignored for the train dataset" in told and reason in told
    with pytest.raises((KeyError, TypeError, ValueError)):
        _prepared_ids(Dataset.from_list(_chat_rows()).remove_columns("text"), formatter)


def test_an_ignored_formatter_is_named(capsys):
    dataset = Dataset.from_list([{"story": "once"}])
    assert _prepared_ids(dataset, lambda row: "new", dataset_text_field = "story") == _ids(["once"])
    assert "`formatting_func` is ignored for the train dataset, because its `story` is used" in capsys.readouterr().out
