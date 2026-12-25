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

import inspect

import pytest
from datasets import Dataset, IterableDataset, load_from_disk

import unsloth_zoo.dataset_num_proc as dataset_num_proc
import unsloth_zoo.dataset_utils as dataset_utils

trl_data_utils = pytest.importorskip("trl.data_utils")
if not hasattr(trl_data_utils, "pack_dataset"):
    pytest.skip("this TRL has no pack_dataset", allow_module_level = True)
STRATEGIES = ["bfd"]
if "strategy" in inspect.signature(trl_data_utils.pack_dataset).parameters:
    STRATEGIES.append("wrapped")


def _pack(dataset, seq_length, strategy, map_kwargs):
    if len(STRATEGIES) == 1:
        return trl_data_utils.pack_dataset(dataset, seq_length, map_kwargs)
    return trl_data_utils.pack_dataset(dataset, seq_length, strategy, map_kwargs)


class Tokenizer:
    pad_token_id = 0
    bos_token = None
    eos_token = None
    chat_template = None

    def __call__(self, texts, **kwargs):
        if isinstance(texts, str):
            return {"input_ids": [int(x) for x in texts.split()]}
        return {"input_ids": [[int(x) for x in text.split()] for text in texts]}


class Args:
    max_length = 64
    dataset_text_field = "text"
    remove_unused_columns = True
    packing_strategy = "bfd"
    dataset_num_proc = None


class Trainer:
    model = None
    completion_only_loss = False
    data_collator = None


def _rows(n = 2300):
    return Dataset.from_dict(
        {"input_ids": [[i % 997 + 1] * (3 + (i * 7) % 40) for i in range(n)]}
    )


def _prepare(dataset, monkeypatch, workers, strategy = "bfd"):
    args = Args()
    args.packing_strategy = strategy
    monkeypatch.setattr(dataset_num_proc, "get_dataset_num_proc", lambda *a, **k: workers)
    monkeypatch.setattr(dataset_utils, "pack_dataset", _pack, raising = False)
    out = dataset_utils.sft_prepare_dataset(Trainer(), dataset, Tokenizer(), args, True, None, "train")
    return out.with_format(None).to_dict()


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_trainer_rows_are_the_same_for_any_worker_count(monkeypatch, strategy):
    monkeypatch.delenv("UNSLOTH_PACK_CACHE_DIR", raising = False)
    expected = _pack(_rows(), 64, strategy, {}).to_dict()
    assert _pack(_rows(), 64, strategy, {"num_proc": 2}).to_dict() != expected
    # Text rows: only the tokenizing path passes the worker count on to packing.
    text = Dataset.from_dict({"text": [" ".join(map(str, x)) for x in _rows()["input_ids"]]})
    for workers in (None, 1, 2, 3):
        assert _prepare(text, monkeypatch, workers, strategy)["input_ids"] == expected["input_ids"]


def _alike(dataset, map_kwargs, strategy = "bfd"):
    return _pack(dataset_utils.same_rows_when_packed(dataset), 64, strategy, map_kwargs)


def test_rows_another_worker_count_left_in_the_disk_cache_are_not_reused(tmp_path):
    _rows().save_to_disk(str(tmp_path / "rows"))
    dataset = load_from_disk(str(tmp_path / "rows"))
    expected = _pack(_rows(), 64, "bfd", {}).to_dict()["input_ids"]
    old = _pack(dataset, 64, "bfd", {"num_proc": 2})
    assert old.cache_files and old.to_dict()["input_ids"] != expected
    assert _pack(dataset, 64, "bfd", {}).to_dict()["input_ids"] != expected  # the trap: the old rows come back
    fingerprint = dataset._fingerprint
    packed = _alike(dataset, {"num_proc": 2})
    assert packed.to_dict()["input_ids"] == expected
    assert dataset._fingerprint == fingerprint and type(dataset) is type(packed) is Dataset
    assert _alike(load_from_disk(str(tmp_path / "rows")), {"num_proc": 3}).cache_files == packed.cache_files


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("n", [1600, 2300])
def test_large_datasets_are_packed_by_workers_into_the_same_rows(monkeypatch, tmp_path, strategy, n):
    monkeypatch.setattr(dataset_utils, "_PACK_MIN_ROWS_FOR_WORKERS", 800)
    _rows(n).save_to_disk(str(tmp_path / "rows"))
    expected = _pack(_rows(n), 64, strategy, {"batch_size": 100})
    seen = []
    inner = Dataset.map
    monkeypatch.setattr(Dataset, "map", lambda self, *a, **k: seen.append((len(self), k.get("num_proc"))) or inner(self, *a, **k))
    for given, used in ((3, 2), (8, 8), (1, None), (None, None)):
        dataset = load_from_disk(str(tmp_path / "rows"))
        dataset._fingerprint += str(given)  # each count packs anew
        seen.clear()
        packed = _alike(dataset, {"num_proc": given, "batch_size": 100}, strategy)
        assert packed.to_dict() == expected.to_dict() and packed.features == expected.features
        assert seen == [(1600, used)] + ([(700, None)] if n == 2300 else [])


def test_streams_pass_through_and_one_batch_stays_one_batch(tmp_path):
    stream = IterableDataset.from_generator(lambda: iter([{"input_ids": [1]}]))
    assert dataset_utils.same_rows_when_packed(stream) is stream
    expected = _pack(_rows(), 64, "bfd", {"batch_size": None}).to_dict()
    assert _alike(_rows(), {"batch_size": None, "num_proc": 2}).to_dict() == expected


def test_the_cpu_trainers_preparation_packs_alike():
    from trl.trainer import sft_trainer
    if not hasattr(sft_trainer, "pack_dataset"):
        pytest.skip("this TRL packs elsewhere")
    from unsloth_zoo.cpu.trainer import _same_rows_for_any_num_proc
    expected = _pack(_rows(), 64, "bfd", {}).to_dict()
    original = sft_trainer.pack_dataset
    args = (_rows(), 64) + (("bfd",) if len(STRATEGIES) > 1 else ()) + ({"num_proc": 3},)
    with _same_rows_for_any_num_proc():
        assert sft_trainer.pack_dataset(*args).to_dict() == expected
        assert sft_trainer.pack_dataset(_rows(), 64, map_kwargs = {"num_proc": 2}).to_dict() == expected
    assert sft_trainer.pack_dataset is original
