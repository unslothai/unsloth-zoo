# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Nobody set dataset_num_proc: maps start workers only where these save time."""

import types

import pytest
from datasets import Dataset, arrow_dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from unsloth_zoo import dataset_num_proc, dataset_utils
from unsloth_zoo.temporary_patches.datasets_batched_tokenize import patch_datasets_map_batched_tokenize

AUTO = dataset_num_proc.AutoWorkers(2)


class _Started(Exception):
    pass


@pytest.fixture(autouse = True)
def workers(monkeypatch):
    def pool(*args, **kwargs):
        raise _Started

    monkeypatch.delenv(dataset_num_proc.NUM_PROC_ENV_VAR, raising = False)
    # datasets leaves "false" here when the pool below raises.
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    monkeypatch.setattr(dataset_num_proc, "_workers_unusable_reason", lambda: None)
    monkeypatch.setattr(dataset_num_proc, "_auto_num_proc", lambda: 2)
    monkeypatch.setattr(dataset_num_proc, "_clamp_by_memory", lambda n: n)
    # On a Mac unsloth_zoo leaves datasets alone, as there are no automatic workers.
    monkeypatch.setattr(Dataset, "map", Dataset.map)
    patch_datasets_map_batched_tokenize()
    # datasets 5 calls mp.Pool, older ones import Pool by name.
    monkeypatch.setattr(arrow_dataset if hasattr(arrow_dataset, "Pool") else arrow_dataset.mp, "Pool", pool)


def _started(work):
    try:
        work()
    except _Started:
        return True
    return False


def _tokenizer():
    backend = Tokenizer(models.WordLevel({"<unk>": 0, "<eos>": 1, "a": 2, "b": 3}, unk_token = "<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object = backend, unk_token = "<unk>", eos_token = "<eos>", pad_token = "<eos>",
        chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}",
    )


class _Slow:
    is_fast = False

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer

    def __getattr__(self, name):
        return getattr(self.__dict__["_tokenizer"], name)

    def __call__(self, *args, **kwargs):
        return self._tokenizer(*args, **kwargs)


def _data(kind, n):
    if kind == "text":
        return Dataset.from_dict({"text": ["a b"] * n})
    turn = lambda role: [{"role": role, "content": "a b"}]  # noqa: E731
    if kind == "messages":
        return Dataset.from_dict({"messages": [turn("user") + turn("assistant")] * n})
    return Dataset.from_dict({"other": ["a b"] * n})


def _prepare(kind, n, num_proc = None, tokenizer = None):
    trainer = types.SimpleNamespace(model = None, data_collator = None)
    args = types.SimpleNamespace(
        max_length = 128, dataset_text_field = "text", remove_unused_columns = True,
        dataset_num_proc = num_proc or dataset_num_proc.get_dataset_num_proc(None, serial_as_none = False),
    )
    func = (lambda rows: [x for x in rows["other"]]) if kind == "formatting_func" else None
    return dataset_utils.sft_prepare_dataset(
        trainer, _data(kind, n), tokenizer or _tokenizer(), args, False, func, "train",
    )


@pytest.mark.parametrize("kind, n, started", [
    ("text", 64, False),
    ("text", 10_500, False),
    ("messages", 9_000, False),
    ("messages", 10_500, True),
    ("formatting_func", 9_000, False),
    ("formatting_func", 10_500, True),
])
def test_sft_starts_workers_only_for_many_rows_of_python_work(kind, n, started):
    assert _started(lambda: _prepare(kind, n)) is started


def test_a_count_set_by_the_user_and_a_slow_tokenizer_keep_workers(monkeypatch):
    assert _started(lambda: _prepare("text", 64, num_proc = 2))
    slow = _Slow(_tokenizer())
    assert _started(lambda: _prepare("text", 5_500, tokenizer = slow))
    assert not _started(lambda: _prepare("text", 64, tokenizer = slow))
    monkeypatch.setenv(dataset_num_proc.NUM_PROC_ENV_VAR, "2")
    assert _started(lambda: _prepare("text", 64))


def test_other_trainers_maps_and_filters_follow_the_same_rule():
    few, many = _data("text", 4_000), _data("text", 6_000)
    for run in (lambda d, n: d.map(lambda row: row, num_proc = n), lambda d, n: d.filter(lambda row: True, num_proc = n)):
        assert not _started(lambda: run(few, AUTO))
        assert _started(lambda: run(many, AUTO)) and _started(lambda: run(few, 2))


def test_text_keeps_workers_when_the_tokenizer_threads_are_off(monkeypatch):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    assert _started(lambda: _prepare("text", 10_500))
    assert not _started(lambda: _prepare("text", 9_000))


@pytest.mark.parametrize("n, env, started", [
    (4_000, "2", False), (6_000, "2", True), (6_000, None, False), (20_000, None, True),
])
def test_responses_only_keeps_the_count_from_the_environment(monkeypatch, n, env, started):
    if env:
        monkeypatch.setenv(dataset_num_proc.NUM_PROC_ENV_VAR, env)
    trainer = types.SimpleNamespace(
        train_dataset = Dataset.from_dict({"input_ids": [[2, 3, 0]] * n}), eval_dataset = None,
        args = types.SimpleNamespace(packing = False),
    )
    assert _started(lambda: dataset_utils.train_on_responses_only(trainer, "a", "b", tokenizer = _tokenizer())) is started
