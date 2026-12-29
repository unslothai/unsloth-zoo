# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""The source is copied into the compiled trainer, so it must import its helpers."""

import ast
import builtins
import inspect
import textwrap
from types import SimpleNamespace

import pytest
from typing import Any, Callable, Optional, Union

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


def _prepared_ids(dataset, formatting_func):
    trainer = SimpleNamespace(model = None, completion_only_loss = None, data_collator = None)
    args = SimpleNamespace(max_length = 64, dataset_text_field = "text", dataset_num_proc = 1)
    out = dataset_utils.sft_prepare_dataset(
        trainer, dataset, _Tokenizer(), args, False, formatting_func, "train"
    )
    return [row["input_ids"] for row in out]


def _render(conversation):
    user, answer = conversation
    return f"User: {user['content']} Assistant: [{answer['content']}]"


@pytest.mark.parametrize(
    "formatter",
    [
        lambda row: _render(row["conversations"]),
        # One call per batch, as in the Unsloth notebooks.
        lambda rows: [_render(c) for c in rows["conversations"] if isinstance(c, list)] or [""],
    ],
    ids = ["row", "batch"],
)
@pytest.mark.parametrize("kind", ["text", "no_text", "stream"])
def test_the_formatter_wins_over_a_text_column(formatter, kind):
    dataset = Dataset.from_list(_chat_rows())
    if kind == "no_text":
        dataset = dataset.remove_columns("text")
    elif kind == "stream":
        dataset = dataset.to_iterable_dataset()
    tok = _Tokenizer()
    want = [tok(_render(r["conversations"]) + tok.eos_token)["input_ids"] for r in _chat_rows()]
    assert _prepared_ids(dataset, formatter) == want


def _fails_on_a_row(rows):
    return {"text": [_render(c) for c in rows["conversations"]]}


@pytest.mark.parametrize("formatter", [_fails_on_a_row, lambda rows: {"text": rows["text"]}])
def test_a_map_function_as_formatter_keeps_the_text_column(formatter):
    tok = _Tokenizer()
    want = [tok(r["text"] + tok.eos_token)["input_ids"] for r in _chat_rows()]
    assert _prepared_ids(Dataset.from_list(_chat_rows()), formatter) == want
