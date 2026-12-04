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

"""A "ram" frozen table is read into the page cache sequentially (sync or in the background), covering exactly the
table's own byte ranges; "disk" / "gpu" tables and UNSLOTH_FROZEN_TABLE_WARM=0 read nothing extra."""

import json
import mmap
import os
import time

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from unsloth_zoo import frozen_table_store as fts
from unsloth_zoo.frozen_table_store import FrozenTableStore, resolve_tensor_locations

pytestmark = pytest.mark.skipif(not hasattr(os, "pread"), reason = "no os.pread on this platform")


@pytest.fixture
def table(tmp_path):
    torch.manual_seed(0)
    shards = [torch.randn(n, 24).to(torch.bfloat16) for n in (300, 17, 1, 450)]
    weight_map, per_file = {}, [{}, {}]
    for i, t in enumerate(shards):
        per_file[i % 2][f"t.shard_{i}.weight"] = t
        per_file[i % 2][f"pad_{i}"] = torch.arange(5 + i, dtype = torch.int8)
    for f, tensors in enumerate(per_file):
        name = f"model-{f:05d}.safetensors"
        save_file(tensors, str(tmp_path / name))
        weight_map.update(dict.fromkeys(tensors, name))
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    names = [f"t.shard_{i}.weight" for i in range(len(shards))]
    return str(index), names, torch.cat(shards)


def _spy_pread(monkeypatch):
    calls = []
    real = os.pread

    def spy(fd, n, off):
        calls.append((fd, n, off))
        return real(fd, n, off)

    monkeypatch.setattr(fts.os, "pread", spy)
    return calls


def _covered(calls):
    return {(off, off + n) for _, n, off in calls}


def _wait(store, timeout = 10.0):
    t = time.time()
    while store.warm_stats["seconds"] is None and time.time() - t < timeout:
        time.sleep(0.01)
    return store.warm_stats


@pytest.mark.parametrize("how", ["sync", "background"])
def test_ram_table_is_read_once_over_its_own_ranges(table, monkeypatch, how):
    index, names, full = table
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_WARM", how)
    calls = _spy_pread(monkeypatch)
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode = "ram", reader = "mmap")
    stats = _wait(store)
    assert stats["seconds"] is not None and stats["how"] == how
    locs = resolve_tensor_locations(index, names = names)
    expect = 0
    for loc in locs.values():
        start = (loc.offset // mmap.PAGESIZE) * mmap.PAGESIZE
        end = min(((loc.offset + loc.nbytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE,
                  os.path.getsize(loc.path))
        expect += end - start
        # every tensor's bytes were read by some chunk
        assert any(a <= loc.offset and loc.offset + loc.nbytes <= b for a, b in _covered(calls)), loc.name
    assert stats["bytes"] == expect and stats["done"] == expect
    # the warm-up changes nothing the gather returns
    ids = torch.randint(0, full.shape[0], (7, 11))
    assert torch.equal(store.gather(ids), F.embedding(ids, full))
    store.close()


@pytest.mark.parametrize("mode", ["disk", "gpu"])
def test_other_modes_read_nothing_up_front(table, monkeypatch, mode):
    index, names, _ = table
    calls = _spy_pread(monkeypatch)
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode = mode, reader = "mmap")
    assert not calls and getattr(store, "warm_stats", None) is None
    store.close()


def test_warm_off_keeps_willneed_only(table, monkeypatch):
    index, names, _ = table
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_WARM", "0")
    calls = _spy_pread(monkeypatch)
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode = "ram", reader = "mmap")
    assert not calls and getattr(store, "warm_stats", None) is None
    if hasattr(mmap, "MADV_WILLNEED"):
        assert any(c[3] == mmap.MADV_WILLNEED for c in store.madvise_calls)
    store.close()


def test_close_during_background_warm_is_safe(table, monkeypatch):
    index, names, full = table
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_WARM", "background")
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode = "ram", reader = "mmap")
    store.close()
    _wait(store)  # finishes (or stops reading) without raising


def test_close_stops_background_warm(table, monkeypatch):
    index, names, _ = table
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_WARM", "background")
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_WARM_THREADS", "1")
    monkeypatch.setattr(fts, "_aligned_range", lambda o, n, size: (0, size))
    started, real = [], os.pread

    def slow(fd, n, off):
        started.append(off)
        time.sleep(0.3)
        return real(fd, n, off)

    monkeypatch.setattr(fts.os, "pread", slow)
    store = FrozenTableStore.from_checkpoint(index, {"weight": names}, mode = "ram", reader = "mmap")
    store.close()
    stats = _wait(store)
    assert stats["seconds"] is not None and len(started) < 4  # 4 shards = 4 jobs; stopped after the first


def test_interpreter_exit_does_not_wait_for_background_warm(table, tmp_path):
    import subprocess
    import sys
    index, names, _ = table
    root = os.path.dirname(os.path.dirname(os.path.abspath(fts.__file__)))
    script = tmp_path / "exit.py"
    script.write_text(
        "import os, sys, time\n"
        "from unsloth_zoo import frozen_table_store as fts\n"
        "real = os.pread\n"
        "fts.os.pread = lambda fd, n, off: (time.sleep(30), real(fd, n, off))[1]\n"
        f"assert fts.__file__.startswith({root!r})\n"
        f"store = fts.FrozenTableStore.from_checkpoint({index!r}, {{'weight': {names!r}}}, mode='ram', reader='mmap')\n"
        "time.sleep(1)\n"  # the warm-up is under way when the program ends
        "print(time.time())\n"
    )
    env = dict(os.environ, UNSLOTH_FROZEN_TABLE_WARM = "background", UNSLOTH_FROZEN_TABLE_WARM_THREADS = "1",
               PYTHONPATH = os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")])))
    out = subprocess.run([sys.executable, str(script)], env = env, check = True, timeout = 300, capture_output = True, text = True)
    exit_s = time.time() - float(out.stdout.strip().splitlines()[-1])
    assert exit_s < 20, exit_s  # each pending 16 MiB read sleeps 30 s


def test_ram_warm_up_reads_in_small_pieces(tmp_path, monkeypatch):
    # Each pread allocates a fresh bytes object per thread: 16 MiB reads kept ~64 MiB of anonymous memory per process
    # (glibc's raised mmap threshold), which a "ram" table promises not to hold. The whole table is still read.
    rows = 5 * 1024 * 1024 // (64 * 2)  # 5 MiB of bf16 rows
    save_file({"t.weight": torch.zeros(rows, 64, dtype = torch.bfloat16)}, str(tmp_path / "model.safetensors"))
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"metadata": {}, "weight_map": {"t.weight": "model.safetensors"}}))
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_WARM", "sync")
    calls = _spy_pread(monkeypatch)
    store = FrozenTableStore.from_checkpoint(str(index), {"weight": ["t.weight"]}, mode = "ram", reader = "mmap")
    stats = _wait(store)
    assert calls and max(n for _, n, _ in calls) <= 1024 * 1024
    assert stats["done"] == stats["bytes"] >= rows * 64 * 2
    store.close()
