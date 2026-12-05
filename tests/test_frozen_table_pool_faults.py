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

"""Frozen-table reads under faults: a failed pread chunk never returns while sibling chunks still write the staging
buffer (a retry reuses it), and a RAM-mode warm-up whose workers cannot all start neither raises out of the load
nor closes descriptors a started worker still reads."""

import os
import threading
import time

import pytest
import torch
import torch.nn.functional as F

from unsloth_zoo import frozen_table_store as fts
from unsloth_zoo.frozen_table_store import FrozenTableStore

pytestmark = pytest.mark.skipif(not hasattr(os, "pread"), reason = "no os.pread on this platform")

from test_frozen_table_warm import table  # noqa: E402,F401  (fixture)


@pytest.mark.skipif(not hasattr(os, "preadv"), reason = "the injected fault patches os.preadv")
def test_pread_error_waits_for_sibling_chunks(table, monkeypatch):
    index, names, full = table
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_WARM", "0")
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode = "disk", reader = "pread")
    store.pread_threads = 4
    real = os.preadv
    late, raised, first = [], threading.Event(), threading.Lock()
    state = {"failed": False}

    def preadv(fd, views, off):
        with first:
            fail = not state["failed"]
            state["failed"] = True
        if fail:
            raise OSError("injected read error")
        time.sleep(0.2)
        if raised.is_set():
            late.append(off)
        return real(fd, views, off)

    monkeypatch.setattr(fts.os, "preadv", preadv)
    # Rows far apart: one coalesced run per row, so several chunks go to the pool.
    ids = torch.arange(0, full.shape[0], 37)
    with pytest.raises(OSError, match = "injected"):
        store.gather(ids)
    raised.set()
    time.sleep(0.5)
    assert late == [], f"chunks wrote the staging buffer after the read raised: {late}"
    monkeypatch.setattr(fts.os, "preadv", real)
    assert torch.equal(store.gather(ids), F.embedding(ids, full))
    store.close()


def test_warm_worker_start_failure_falls_back_to_demand_reads(table, monkeypatch):
    index, names, full = table
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_WARM", "sync")
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_WARM_THREADS", "3")
    real_start = threading.Thread.start
    reading, release = threading.Event(), threading.Event()
    closed_while_reading = []
    real_pread, real_close = os.pread, os.close
    warm_fds = set()
    count = {"n": 0}
    inflight = {"n": 0}
    lock = threading.Lock()

    def start(self):
        if self.name == "unsloth-table-warm":
            count["n"] += 1
            if count["n"] == 2:
                raise RuntimeError("can't start new thread")
        return real_start(self)

    def pread(fd, n, off):
        if threading.current_thread().name != "unsloth-table-warm":
            return real_pread(fd, n, off)
        with lock:
            warm_fds.add(fd)
            inflight["n"] += 1
        try:
            reading.set()
            release.wait(0.3)
            return real_pread(fd, n, off)
        finally:
            with lock:
                inflight["n"] -= 1

    def close(fd):
        with lock:
            if fd in warm_fds and inflight["n"] > 0:
                closed_while_reading.append(fd)
        return real_close(fd)

    monkeypatch.setattr(threading.Thread, "start", start)
    monkeypatch.setattr(fts.os, "pread", pread)
    monkeypatch.setattr(fts.os, "close", close)
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode = "ram", reader = "mmap")
    release.set()
    stats = store.warm_stats
    assert "can't start new thread" in stats.get("error", "")
    assert stats["seconds"] is not None
    assert closed_while_reading == []
    ids = torch.randint(0, full.shape[0], (5, 9))
    assert torch.equal(store.gather(ids), F.embedding(ids, full))
    store.close()


def test_background_warm_thread_start_failure_does_not_fail_the_load(table, monkeypatch):
    index, names, full = table
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_WARM", "background")
    real_start = threading.Thread.start
    dups, closes = [], []
    real_dup, real_close = os.dup, os.close

    def start(self):
        if self.name == "unsloth-table-warm":
            raise RuntimeError("can't start new thread")
        return real_start(self)

    def dup(fd):
        out = real_dup(fd)
        dups.append(out)
        return out

    def close(fd):
        closes.append(fd)
        return real_close(fd)

    monkeypatch.setattr(threading.Thread, "start", start)
    monkeypatch.setattr(fts.os, "dup", dup)
    monkeypatch.setattr(fts.os, "close", close)
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode = "ram", reader = "mmap")
    assert dups and set(dups) <= set(closes), "warm-up descriptors leaked"
    assert "can't start new thread" in store.warm_stats.get("error", "")
    ids = torch.randint(0, full.shape[0], (4, 6))
    assert torch.equal(store.gather(ids), F.embedding(ids, full))
    store.close()



@pytest.mark.skipif(not hasattr(os, "preadv"), reason = "the injected delay patches os.preadv")
def test_pread_submit_failure_waits_for_submitted_chunks(table, monkeypatch):
    index, names, full = table
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_WARM", "0")
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode = "disk", reader = "pread")
    store.pread_threads = 4
    real = os.preadv
    raised, late = threading.Event(), []

    def preadv(fd, views, off):
        time.sleep(0.2)
        if raised.is_set():
            late.append(off)
        return real(fd, views, off)

    monkeypatch.setattr(fts.os, "preadv", preadv)
    ids = torch.arange(0, full.shape[0], 37)
    store.gather(ids[:2])   # builds the pool
    pool = store._pool
    real_submit = pool.submit
    count = {"n": 0}

    def submit(*args, **kwargs):
        count["n"] += 1
        if count["n"] == 3:
            raise RuntimeError("cannot schedule new futures after shutdown")
        return real_submit(*args, **kwargs)

    monkeypatch.setattr(pool, "submit", submit)
    with pytest.raises(RuntimeError, match = "cannot schedule"):
        store.gather(ids)
    raised.set()
    time.sleep(0.5)
    assert late == [], f"chunks wrote the staging buffer after the read raised: {late}"
    monkeypatch.setattr(pool, "submit", real_submit)
    monkeypatch.setattr(fts.os, "preadv", real)
    assert torch.equal(store.gather(ids), F.embedding(ids, full))
    store.close()


def test_mmap_submit_failure_reads_inline_and_no_read_writes_after_return(table, monkeypatch):
    index, names, full = table
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_WARM", "0")
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode = "disk", reader = "mmap")
    returned, late = threading.Event(), []
    real_pool, real_take = fts._read_pool, fts.np.take
    count = {"n": 0}

    def take(*args, **kwargs):
        if returned.is_set():
            late.append(1)
        return real_take(*args, **kwargs)

    class Pool:
        def __init__(self, pool):
            self.pool = pool

        def submit(self, fn, *args):
            count["n"] += 1
            if count["n"] == 3:
                raise RuntimeError("can't start new thread")

            def slow(*a):
                time.sleep(0.2)
                return fn(*a)

            return self.pool.submit(slow, *args)

    monkeypatch.setattr(fts.np, "take", take)
    monkeypatch.setattr(fts, "_read_pool", lambda threads: Pool(real_pool(threads)))
    ids = torch.tensor([0, 5, 300, 310, 317, 318, 700])   # one read task per shard
    result = store.gather(ids)
    returned.set()
    assert count["n"] == 3
    assert torch.equal(result, F.embedding(ids, full))
    time.sleep(0.5)
    assert late == [], "reads wrote the output after gather returned"
    monkeypatch.setattr(fts, "_read_pool", real_pool)
    monkeypatch.setattr(fts.np, "take", real_take)
    assert torch.equal(store.gather(ids), F.embedding(ids, full))
    store.close()
