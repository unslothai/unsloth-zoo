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

"""KTO's mismatched pairs and unpaired rows (KTO, BCO) must not follow the worker count of the map that builds them."""

import pytest
from datasets import Dataset, load_from_disk

from unsloth_zoo import dataset_utils
from unsloth_zoo.temporary_patches.datasets_same_rows import patch_datasets_map_same_rows

trl_data_utils = pytest.importorskip("trl.data_utils")


@pytest.fixture(autouse = True)
def _patched(monkeypatch):
    monkeypatch.setattr(Dataset, "map", Dataset.map)  # put back what was there
    patch_datasets_map_same_rows()


def add_kl_completion_ids(examples):
    """TRL 1.x KTOTrainer._prepare_dataset's nested function: the completions rotated by one within the batch."""
    examples["KL_completion_ids"] = [examples["completion_ids"][-1]] + examples["completion_ids"][:-1]
    return examples


def _stock(dataset, function, **kwargs):
    """The same map under a name that is not taken: plain `datasets`."""
    return dataset.map(lambda batch: function(batch), batched = True, **kwargs)


def _rows(n):
    return Dataset.from_dict({"completion_ids": [[i, i + 1] for i in range(n)]})


def _pairs(n):
    return Dataset.from_dict({
        "prompt": [f"p{i}" for i in range(n)], "chosen": [f"c{i}" for i in range(n)], "rejected": [f"r{i}" for i in range(n)],
    })


def test_kto_pairs_are_the_same_for_any_worker_count():
    expected = _stock(_rows(103), add_kl_completion_ids, batch_size = 4).to_dict()
    # The premise: stock workers start batches elsewhere.
    assert _stock(_rows(103), add_kl_completion_ids, batch_size = 4, num_proc = 3).to_dict() != expected
    for workers in (None, 1, 2, 3, 5):
        out = _rows(103).map(add_kl_completion_ids, batched = True, batch_size = 4, num_proc = workers)
        assert out.to_dict() == expected and type(out) is Dataset


def test_unpaired_rows_keep_their_order_for_any_worker_count():
    expected = trl_data_utils.unpair_preference_dataset(_pairs(1203)).to_dict()
    assert expected["completion"][999:1001] == ["c999", "r0"]
    columns = ["prompt", "chosen", "rejected"]
    stock = _stock(_pairs(1203), trl_data_utils._unpair_row, remove_columns = columns, num_proc = 2).to_dict()
    assert stock["completion"] != expected["completion"]
    for workers in (1, 2, 3):
        assert trl_data_utils.unpair_preference_dataset(_pairs(1203), num_proc = workers).to_dict() == expected


def test_a_large_dataset_on_disk_keeps_its_workers(tmp_path, monkeypatch):
    n = 4203
    _rows(n).save_to_disk(str(tmp_path / "rows"))
    load = lambda: load_from_disk(str(tmp_path / "rows")).shuffle(seed = 3)  # TRL shuffles before it pairs
    expected = _stock(load(), add_kl_completion_ids, batch_size = 4).to_dict()
    # An older Unsloth left the pairs of 3 workers in the cache: stock `datasets` hands them to one process too.
    pairs = dict(function = add_kl_completion_ids, batched = True, batch_size = 4)
    for workers in (3, None):
        assert Dataset.map.__wrapped__(load(), num_proc = workers, **pairs).to_dict() != expected
    seen = []
    inner = Dataset.map
    monkeypatch.setattr(
        Dataset, "map", lambda self, *a, **k: seen.append((len(self), k.get("num_proc"))) or inner(self, *a, **k)
    )
    files = []
    for workers in (3, 8, None):
        out = load().map(add_kl_completion_ids, batched = True, batch_size = 4, num_proc = workers)
        assert out.to_dict() == expected
        files.append(out.cache_files)
    assert seen[:3] == [(n, 3), (4192, 2), (11, None)]  # the call, then the shared part and the rest
    assert files[0] == files[1] == files[2]  # a second start finds the first one's rows


def test_other_maps_are_left_alone(monkeypatch):
    monkeypatch.setattr(dataset_utils, "same_rows_when_packed", None)
    assert _rows(5).map(lambda x: x, num_proc = 2).to_dict() == _rows(5).to_dict()
    assert patch_datasets_map_same_rows() is None  # already there
