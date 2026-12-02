# SPDX-License-Identifier: AGPL-3.0-only
# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
"""Auto mode keeps a frozen table in "ram" (its whole file range prefetched into the page cache) only if it fits
beside what host RAM is already promised to: other "ram" tables (page cache that free RAM does not subtract) and
the layers an offload_layers load still has to move to host RAM. Each table used to be checked alone, so
DeepSeek-V4.1's two 51.5 GiB engram tables were both prefetched next to a 103 GiB offloaded model."""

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
    free(3)   # each table is under half of free RAM, both together are not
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
