# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Auto mode keeps a frozen table in "ram" only if it fits beside other "ram" tables and offload layers still to come."""

import gc

import pytest
import torch
from safetensors.torch import save_file

from unsloth_zoo import block_swap
from unsloth_zoo import frozen_table_store as fts
from unsloth_zoo.frozen_table_store import FrozenTableStore


def _table(tmp_path, name, rows = 64, cols = 32):
    path = tmp_path / f"{name}.safetensors"
    save_file({"weight": torch.randn(rows, cols).to(torch.bfloat16)}, str(path))
    return FrozenTableStore.from_checkpoint(str(path), {"weight": ["weight"]}, mode = "auto")


@pytest.fixture
def host(monkeypatch):
    gc.collect()
    monkeypatch.setattr(fts, "_SMALL_TABLE_BYTES", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.delenv("UNSLOTH_FROZEN_TABLE", raising = False)
    nbytes = 64 * 32 * 2

    def free(times):
        monkeypatch.setattr(fts, "_available_host_bytes", lambda: int(times * nbytes))
    return nbytes, free


def test_two_tables_that_fit_alone_but_not_together(tmp_path, host):
    nbytes, free = host
    free(3)
    first, second = _table(tmp_path, "a"), _table(tmp_path, "b")
    assert first.mode == "ram"
    assert second.mode == "disk"
    first.close(), second.close()   # closed stores release their claim even while still referenced
    free(5)   # both fit
    a, b = _table(tmp_path, "c"), _table(tmp_path, "d")
    assert (a.mode, b.mode) == ("ram", "ram")
    a.close(), b.close()


class _Load:
    def __init__(self, layers, shape_bytes, done = ()):
        self.n, self.layers, self.indices = len(shape_bytes), layers, list(range(len(shape_bytes)))
        self.shape_bytes, self.done = dict(enumerate(shape_bytes)), set(done)


def test_offload_load_still_to_come_is_counted(tmp_path, host, monkeypatch):
    nbytes, free = host
    free(4)
    loads = __import__("weakref").WeakSet()
    monkeypatch.setattr(block_swap, "_ACTIVE_HOST_LOADS", loads)
    state = _Load([object()] * 2, [nbytes, nbytes])
    loads.add(state)
    t = _table(tmp_path, "a")
    assert t.mode == "disk"   # 1 table + 2 layers to come > half of 4 tables of free RAM
    t.close()
    state.done = {0, 1}       # moved: free RAM shows them now
    t = _table(tmp_path, "b")
    assert t.mode == "ram"
    t.close()
    # A load that has not seen its model yet cannot size itself: stay on disk.
    pending = [_Load(None, []), _Load(None, [1])]   # strong refs: the set is weak
    loads.update(pending)
    t = _table(tmp_path, "c")
    assert t.mode == "disk"
    t.close()
    del state, pending


def test_table_put_on_disk_during_an_unsized_load_moves_to_ram_at_first_gather(tmp_path, host, monkeypatch):
    nbytes, free = host
    free(8)
    loads = __import__("weakref").WeakSet()
    monkeypatch.setattr(block_swap, "_ACTIVE_HOST_LOADS", loads)
    pending = _Load(None, [nbytes])   # an offload_layers load that has not seen its model yet
    loads.add(pending)
    t = _table(tmp_path, "a")
    explicit = FrozenTableStore.from_checkpoint(str(tmp_path / "a.safetensors"), {"weight": ["weight"]}, mode = "disk")
    assert (t.mode, explicit.mode) == ("disk", "disk")
    ids = torch.tensor([[3, 1, 3, 60]])
    expected = t.gather(ids)     # still loading: the decision waits
    assert t.mode == "disk"
    pending.layers, pending.shape_bytes, pending.indices = [object()], {0: nbytes}, [0]   # sized: 1 layer to come
    before = fts.FROZEN_TABLE_STATS.get("promoted_to_ram", 0)
    out = t.gather(ids)
    assert t.mode == "ram" and t in fts._RAM_STORES
    assert fts.FROZEN_TABLE_STATS.get("promoted_to_ram", 0) == before + 1
    assert torch.equal(out, expected)
    assert explicit.gather(ids) is not None and explicit.mode == "disk"   # an explicit mode is never changed
    # Counted as a claim: a second deferred table that no longer fits stays on disk.
    pending2 = _Load(None, [nbytes])
    loads.add(pending2)
    t2 = _table(tmp_path, "b")
    loads.discard(pending2)
    free(3)   # 1 ram table + 1 layer to come + this table > half of 3 tables
    t2.gather(ids)
    assert t2.mode == "disk" and not t2._deferred
    t.close(), t2.close(), explicit.close()
    del pending, pending2
