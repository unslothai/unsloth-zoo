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

"""The rows a later batch looks up in a frozen table are read in the background, ahead of the lookup. CPU only."""

import importlib.util
import itertools
import os
import threading

import pytest
import torch

from unsloth_zoo import frozen_table_store as fts

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("_frozen_table_store_tests", os.path.join(_HERE, "test_frozen_table_store.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)
tiny_qwen4, needs_qwen4 = base.tiny_qwen4, base.needs_qwen4


@pytest.fixture(autouse=True)
def _defaults(monkeypatch):
    monkeypatch.delenv("UNSLOTH_FROZEN_TABLE_READ_AHEAD", raising=False)
    fts.reset_frozen_table_stats()


def _wait():
    fts._ahead_pool(readers=False).submit(lambda: None).result(timeout=60)


def _store(tmp_path, mode="disk", rows=4000):
    full = torch.arange(rows * 16, dtype=torch.float32).view(rows, 16)
    index, names = base._write_sharded(tmp_path, list(full.split([rows // 4, rows // 2, rows - rows // 4 - rows // 2])))
    return full, fts.FrozenTableStore.from_checkpoint(index, {"weight": names}, mode=mode)


@needs_qwen4
@pytest.mark.parametrize("batch", [1, 3])
def test_ids_match_the_model(tiny_qwen4, monkeypatch, batch):
    model = base._load(tiny_qwen4[0], "disk", monkeypatch, torch.float32)
    table = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    seen = []
    gather = table.frozen_table_store.gather
    table.frozen_table_store.gather = lambda ids, **kw: seen.append(ids.clone()) or gather(ids, **kw)
    torch.manual_seed(1)
    tokens = torch.randint(3, 1000, (batch, 40))
    tokens[:, [0, 7, 8, 20]] = 2  # ends of text
    with torch.no_grad():
        model(input_ids=tokens)
    assert torch.equal(table._unsloth_ids_of_tokens(tokens), seen[0])
    row, lengths = tokens[:1], [1, 11, 2, 26]
    alone = [table._unsloth_ids_of_tokens(part) for part in row.split(lengths, dim=1)]
    assert torch.equal(table._unsloth_ids_of_tokens(row, lengths), torch.cat(alone, 1))
    assert torch.equal(table._unsloth_ids_of_tokens(row, lengths[:3]), torch.cat(alone, 1))  # the rest is padding


@needs_qwen4
def test_a_hinted_batch_is_read_and_changes_nothing(tiny_qwen4, monkeypatch):
    model = base._load(tiny_qwen4[0], "disk", monkeypatch, torch.float32)
    tokens = torch.randint(3, 1000, (2, 24), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        want = model(input_ids=tokens).logits
    hint = fts.frozen_table_read_ahead(model)
    before = fts.FROZEN_TABLE_STATS["read_ahead_rows"]
    hint({"input_ids": tokens, "packed_seq_lengths": torch.tensor([24, 24])})
    _wait()
    table = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    unique = table._unsloth_ids_of_tokens(tokens).unique().numel()
    assert fts.FROZEN_TABLE_STATS["read_ahead_rows"] - before == unique
    with torch.no_grad():
        assert torch.equal(model(input_ids=tokens).logits, want)
    monkeypatch.setenv("UNSLOTH_FROZEN_TABLE_READ_AHEAD", "0")
    assert fts.frozen_table_read_ahead(model) is None


@needs_qwen4
def test_a_table_on_the_card_needs_no_hint(tiny_qwen4, monkeypatch):
    model = base._load(tiny_qwen4[0], "gpu", monkeypatch, torch.float32)
    assert fts.frozen_table_read_ahead(model) is None


def test_every_row_is_touched_once(tmp_path, monkeypatch):
    full, store = _store(tmp_path)
    taken = []
    take = fts.np.take
    monkeypatch.setattr(fts.np, "take", lambda view, ids, **kw: taken.append(take(view, ids, **kw)) or taken[-1])
    ids = torch.randint(0, 4000, (3, 700))
    store.read_ahead(ids)
    assert sum(len(t) for t in taken) == ids.unique().numel()
    assert max(len(t) for t in taken) <= fts._AHEAD_ROWS
    monkeypatch.undo()
    assert torch.equal(store.gather(ids), full[ids])


def test_ids_outside_the_table_and_a_warm_table_are_left_alone(tmp_path):
    _, store = _store(tmp_path)
    store.read_ahead(torch.tensor([5, 4000]))
    store.read_ahead(torch.tensor([], dtype=torch.long))
    store.warm_stats = {"seconds": 1.0}
    store.read_ahead(torch.tensor([5]))
    assert fts.FROZEN_TABLE_STATS["read_ahead_rows"] == 0


def test_a_slow_drive_never_blocks_or_breaks_training(tmp_path, monkeypatch):
    _, store = _store(tmp_path)
    module = fts.UnslothFrozenTableEmbedding(4000, 16, dtype=torch.float32)
    module.bind(store)
    module._unsloth_ids_of_tokens = lambda tokens, lengths: tokens
    model = torch.nn.ModuleList([module])
    hint, gate, calls = fts.frozen_table_read_ahead(model), threading.Event(), []

    def read_ahead(self, ids):
        calls.append(ids)
        gate.wait(60)
        raise OSError("drive gone")

    monkeypatch.setattr(fts.FrozenTableStore, "read_ahead", read_ahead)
    for _ in range(100):
        hint({"input_ids": torch.zeros(1, 4, dtype=torch.long)})
    for odd in (None, {}, {"input_ids": [1]}, {"input_ids": torch.zeros(3, dtype=torch.long)}, "x"):
        hint(odd)
    gate.set()
    _wait()
    assert 1 <= len(calls) <= 65
    tokens = torch.zeros(1, 4, dtype=torch.long)
    for _ in range(100):
        hint({"input_ids": tokens, "packed_seq_lengths": [[1], [2, 3]]})
    done = len(calls)
    hint({"input_ids": tokens})
    _wait()
    assert len(calls) == done + 1


def test_a_lookup_takes_the_rows_read_ahead_and_reads_only_the_rest(tmp_path, monkeypatch):
    full, store = _store(tmp_path)
    ids = torch.randperm(4000, generator=torch.Generator().manual_seed(0))[:1000]
    store.read_ahead(ids)
    read = []
    original = fts.FrozenTableStore._read_mmap
    monkeypatch.setattr(
        fts.FrozenTableStore, "_read_mmap", lambda self, plane, uniq, out: read.append(uniq) or original(self, plane, uniq, out))
    assert torch.equal(store.gather(ids.view(10, 100)), full[ids].view(10, 100, 16)) and not read
    other = torch.cat([ids[:900], torch.arange(4000)[~torch.isin(torch.arange(4000), ids)][:50]])
    assert torch.equal(store.gather(other), full[other]) and read[0].numel() == 50
    unrelated = other[900:]
    assert torch.equal(store.gather(unrelated), full[unrelated]) and read[1].numel() == 50
    assert fts.FROZEN_TABLE_STATS["read_ahead_used"] == 1900


def test_a_read_under_way_is_waited_for_and_a_failed_one_replaced(tmp_path, monkeypatch):
    full, store = _store(tmp_path)
    ids, gate, run_all = torch.arange(0, 4000, 3), threading.Event(), fts._run_all
    monkeypatch.setattr(fts, "_run_all", lambda *args: gate.wait(60) and run_all(*args))
    reader = threading.Thread(target=store.read_ahead, args=(ids,))
    reader.start()
    while not store._ahead:
        pass
    threading.Timer(0.2, gate.set).start()
    assert torch.equal(store.gather(ids), full[ids]) and gate.is_set()
    reader.join()
    assert fts.FROZEN_TABLE_STATS["read_ahead_used"] == ids.numel()

    def broken(*args):
        raise OSError("drive gone")

    monkeypatch.setattr(fts, "_run_all", broken)
    with pytest.raises(OSError):
        store.read_ahead(ids[:-1] + 1)
    assert torch.equal(store.gather(ids[:-1] + 1), full[ids[:-1] + 1])


def test_kept_rows_stay_within_their_limit(tmp_path, monkeypatch):
    _, store = _store(tmp_path)
    monkeypatch.setattr(fts, "_AHEAD_KEEP_BYTES", 250 * store.row_bytes)
    for start in range(0, 1000, 100):
        store.read_ahead(torch.arange(start, start + 100))
    assert [int(batch.ids[0]) for batch in store._ahead] == [900, 800]
    read = fts.FROZEN_TABLE_STATS["read_ahead_rows"]
    store.read_ahead(torch.arange(0, 300))
    assert len(store._ahead) == 2 and fts.FROZEN_TABLE_STATS["read_ahead_rows"] == read


@pytest.mark.parametrize("cold", [False, True])
def test_few_rows_are_split_over_threads_only_when_the_drive_is_read(tmp_path, monkeypatch, cold):
    full = torch.arange(4000 * 16, dtype=torch.float32).view(4000, 16)
    index, names = base._write_sharded(tmp_path, [full])
    store = fts.FrozenTableStore.from_checkpoint(index, {"weight": names}, mode="disk")
    pools, pool = [], fts._read_pool
    monkeypatch.setattr(fts, "_read_pool", lambda threads: pools.append(threads) or pool(threads))
    monkeypatch.setattr(fts.time, "perf_counter", itertools.count().__next__ if cold else lambda: 0.0)
    ids = torch.arange(0, 4000, 80)
    out = store.gather(ids)
    monkeypatch.undo()
    assert torch.equal(out, full[ids]) and bool(pools) == cold


@pytest.fixture
def compiling(monkeypatch):
    """CI turns torch.compile off with UNSLOTH_COMPILE_DISABLE=1, read when unsloth_zoo is imported."""
    from unsloth_zoo.temporary_patches import utils

    monkeypatch.setattr(utils, "UNSLOTH_COMPILE_DISABLE", False)
    disabled = torch._dynamo.config.disable
    torch._dynamo.config.disable = False
    torch._dynamo.reset()
    yield
    torch._dynamo.config.disable = disabled
    torch._dynamo.reset()


def _table_with_compiled_ids(tmp_path, backend):
    from unsloth_zoo.temporary_patches.utils import torch_compile_with_fallback

    _, store = _store(tmp_path)
    module = fts.UnslothFrozenTableEmbedding(4000, 16, dtype=torch.float32)
    module.bind(store)
    hashed = torch_compile_with_fallback(fullgraph=True, dynamic=True, backend=backend)(lambda ids: ids * 3 % 4000)
    module._unsloth_ids_of_tokens = lambda tokens, lengths: hashed(tokens)
    return torch.nn.ModuleList([module]), hashed


def test_the_background_thread_compiles_nothing(tmp_path, compiling):
    compiled_in = []

    def backend(gm, example_inputs):
        compiled_in.append(threading.current_thread().name)
        return gm

    model, hashed = _table_with_compiled_ids(tmp_path, backend)
    tokens = torch.arange(1, 9).view(2, 4)
    before = fts.FROZEN_TABLE_STATS["read_ahead_rows"]
    fts.frozen_table_read_ahead(model)(tokens)
    _wait()
    assert fts.FROZEN_TABLE_STATS["read_ahead_rows"] - before == 8
    assert compiled_in == []
    assert torch.equal(hashed(tokens), tokens * 3)  # other threads still compile it
    assert compiled_in == [threading.current_thread().name]


def test_reading_ahead_does_not_change_how_a_training_step_runs(tmp_path, compiling):
    """torch >= 2.13: while a thread compiles, every thread sees is_compiling(). A forward that ran uncompiled for that
    long and a recompute that ran compiled saved other tensors (CheckpointError)."""
    from torch._dynamo.backends.registry import lookup_backend
    from torch.utils.checkpoint import checkpoint

    from unsloth_zoo.temporary_patches.utils import torch_compile_with_fallback

    started, done = threading.Event(), threading.Event()

    def slow_backend(gm, example_inputs):
        started.set()
        done.wait(60)
        return gm

    model, _ = _table_with_compiled_ids(tmp_path, slow_backend)
    partition, graphs = lookup_backend("aot_eager_decomp_partition"), []

    def backend(gm, example_inputs, **kwargs):
        graphs.append(gm)
        return partition(gm, example_inputs, **kwargs)

    @torch_compile_with_fallback(fullgraph=True, dynamic=True, backend=backend)
    def layer(x, w):
        for _ in range(4):
            x = x / (x.sum(-1, keepdim=True) + 1.0)
        return torch.sigmoid(x @ w)

    def step(x, w):
        return checkpoint(layer, x, w, use_reentrant=False)

    x, w = torch.rand(3, 8), torch.rand(8, 8, requires_grad=True)
    step(x, w).sum().backward()  # compiled before, as in a later step
    assert graphs
    want, w.grad = w.grad, None
    fts.frozen_table_read_ahead(model)(torch.arange(1, 9).view(2, 4))
    started.wait(3)
    try:
        out = step(x, w)
    finally:
        done.set()
        _wait()
    out.sum().backward()
    assert torch.allclose(w.grad, want)
