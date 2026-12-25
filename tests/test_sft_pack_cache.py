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

import json
import os
import subprocess
import sys
import textwrap

import pytest
from datasets import Dataset

import unsloth_zoo.dataset_utils as dataset_utils
from unsloth_zoo.dataset_utils import sft_prepare_dataset

trl_data_utils = pytest.importorskip("trl.data_utils")
if not hasattr(trl_data_utils, "pack_dataset"):
    pytest.skip("this TRL has no pack_dataset", allow_module_level = True)


def _trl_pack(*args, **kwargs):
    # TRL < 0.20 has no strategy argument; Unsloth's generated trainer drops it there too.
    import inspect
    if "strategy" not in inspect.signature(trl_data_utils.pack_dataset).parameters:
        args = args[:2] + args[3:]
    return trl_data_utils.pack_dataset(*args, **kwargs)


class Tokenizer:
    pad_token_id = 0
    bos_token = None
    chat_template = None


class Args:
    max_length = 32
    dataset_text_field = "text"
    remove_unused_columns = True
    packing_strategy = "bfd"
    dataset_num_proc = 1


class Trainer:
    model = None
    completion_only_loss = True
    data_collator = None


def _rows(n = 300, edit = None):
    rows = {"input_ids": [], "completion_mask": []}
    for i in range(n):
        k = 3 + (i * 7) % 20
        rows["input_ids"].append([(i * 31 + j) % 997 + 1 for j in range(k)])
        rows["completion_mask"].append([int(j >= k // 2) for j in range(k)])
    if edit is not None:
        rows["completion_mask"][edit][-1] = 1 - rows["completion_mask"][edit][-1]
    return Dataset.from_dict(rows)


@pytest.fixture
def counted_pack(monkeypatch):
    calls = []

    def pack(*args, **kwargs):
        calls.append(1)
        return _trl_pack(*args, **kwargs)

    monkeypatch.setattr(dataset_utils, "pack_dataset", pack, raising = False)
    return calls


def _prepare(dataset):
    return sft_prepare_dataset(Trainer(), dataset, Tokenizer(), Args(), True, None, "train")


def test_cache_off_by_default(counted_pack, monkeypatch, tmp_path):
    monkeypatch.delenv("UNSLOTH_PACK_CACHE_DIR", raising = False)
    _prepare(_rows())
    _prepare(_rows())
    assert len(counted_pack) == 2
    assert not any(tmp_path.iterdir())


def test_warm_hit_skips_packing_and_matches(counted_pack, monkeypatch, tmp_path):
    monkeypatch.delenv("UNSLOTH_PACK_CACHE_DIR", raising = False)
    reference = _prepare(_rows()).to_dict()
    monkeypatch.setenv("UNSLOTH_PACK_CACHE_DIR", str(tmp_path))
    cold = _prepare(_rows())
    warm = _prepare(_rows())
    assert len(counted_pack) == 2
    assert cold.to_dict() == reference and warm.to_dict() == reference
    assert set(warm.column_names) == set(reference)
    assert warm.cache_files
    assert sorted(p.name.startswith("packed_") for p in tmp_path.iterdir()) == [True]

    edited = _prepare(_rows(edit = 5))
    assert len(counted_pack) == 3
    target = "labels" if "labels" in reference else "completion_mask"
    assert edited.to_dict()[target] != reference[target]
    assert edited.to_dict()["input_ids"] == reference["input_ids"]
    assert len(list(tmp_path.iterdir())) == 2


def test_formatted_input_bypasses_cache(counted_pack, monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_PACK_CACHE_DIR", str(tmp_path))
    _prepare(_rows())
    assert len(counted_pack) == 1 and len(list(tmp_path.iterdir())) == 1

    def mask(batch):
        batch["completion_mask"] = [[0] * len(x) for x in batch["completion_mask"]]
        return batch

    for formatted in (_rows().with_transform(mask), _rows().with_format("numpy")):
        n = len(counted_pack)
        lookup = dataset_utils._pack_cache_lookup(formatted, 32, "bfd", {"num_proc": 1})
        assert lookup == (None, None)
        _prepare(formatted)
        assert len(counted_pack) == n + 1
    assert len(list(tmp_path.iterdir())) == 1


def test_key_covers_settings_and_row_order(tmp_path):
    rows = _rows().select_columns(["input_ids"])
    key = dataset_utils._pack_cache_key
    base = key(rows, 32, "bfd", {"num_proc": 1})
    assert base == key(_rows().select_columns(["input_ids"]), 32, "bfd", {"num_proc": 1, "desc": "x"})
    assert base != key(rows, 64, "bfd", {"num_proc": 1})
    assert base != key(rows, 32, "wrapped", {"num_proc": 1})
    assert base == key(rows, 32, "bfd", {"num_proc": 2})  # the rows do not depend on it
    assert base != key(rows, 32, "bfd", {"num_proc": 1, "batch_size": 10})
    assert base != key(rows.select(range(len(rows) - 1, -1, -1)), 32, "bfd", {"num_proc": 1})
    assert base != key(rows.select(range(len(rows) - 1)), 32, "bfd", {"num_proc": 1})
    assert key(Dataset.from_dict({"text": ["a"]}), 32, "bfd", {}) is None


def test_key_frames_chunks():
    from datasets import Features, Sequence, Value, concatenate_datasets
    features = Features({"input_ids": Sequence(Value("int32"))})
    one = Dataset.from_dict({"input_ids": [[7, 1], [9]]}, features = features)
    split = concatenate_datasets([
        Dataset.from_dict({"input_ids": [[1, 7]]}, features = features),
        Dataset.from_dict({"input_ids": [[9]]}, features = features),
    ])
    key = dataset_utils._pack_cache_key
    assert key(one, 32, "bfd", {}) != key(split, 32, "bfd", {})


_WORKER = textwrap.dedent(
    """
    import json, sys
    sys.path.insert(0, sys.argv[1])
    import test_sft_pack_cache as t
    import unsloth_zoo.dataset_utils as du
    calls = []
    def pack(*a, **k):
        calls.append(1)
        return t._trl_pack(*a, **k)
    du.pack_dataset = pack
    out = t._prepare(t._rows())
    print(json.dumps({"calls": len(calls), "data": out.to_dict()}))
    """
)


def _spawn(n, cache):
    env = {**os.environ, "UNSLOTH_PACK_CACHE_DIR": str(cache), "CUDA_VISIBLE_DEVICES": ""}
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", _WORKER, os.path.dirname(__file__)],
            env = env, stdout = subprocess.PIPE, text = True,
        )
        for _ in range(n)
    ]
    outs = [p.communicate(timeout = 600)[0] for p in procs]
    assert all(p.returncode == 0 for p in procs)
    return [json.loads(o.strip().splitlines()[-1]) for o in outs]


def test_concurrent_processes_share_one_entry(counted_pack, monkeypatch, tmp_path):
    monkeypatch.delenv("UNSLOTH_PACK_CACHE_DIR", raising = False)
    reference = _prepare(_rows()).to_dict()
    cold = _spawn(2, tmp_path)
    assert all(r["data"] == reference for r in cold)
    assert [p.name.startswith("packed_") for p in tmp_path.iterdir()] == [True]
    warm = _spawn(3, tmp_path)
    assert [r["calls"] for r in warm] == [0, 0, 0]
    assert all(r["data"] == reference for r in warm)
