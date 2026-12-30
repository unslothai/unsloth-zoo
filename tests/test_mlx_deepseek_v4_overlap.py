# SPDX-License-Identifier: AGPL-3.0-only
import pytest

mx = pytest.importorskip("mlx.core")
language = pytest.importorskip("mlx_vlm.models.deepseek_v4.language")

from mlx_vlm.models.cache import CacheList

from test_mlx_deepseek_v4_pools import _model
from unsloth_zoo.mlx import loader


@pytest.fixture(scope = "module")
def model():
    loader._ensure_deepseek_v4_pool_overlap("deepseek_v4")
    return _model(512).eval()


def _read(model, ids, cache, sizes):
    logits, start = [], 0
    for size in sizes:
        logits.append(model(ids[:, start:start + size], cache = cache).logits)
        mx.eval(logits[-1])
        start += size
    assert start == ids.shape[1]
    return mx.concatenate(logits, axis = 1)


def _same(got, want):
    assert mx.allclose(got, want, atol = 2e-4), mx.abs(got - want).max()


def _moved(saved, cache):
    for entry, old in zip(cache, saved):
        entry.state, entry.meta_state = old.state, old.meta_state
    return cache


def _plain(cache):
    cache[1].caches = cache[1].caches[:3]
    return cache


@pytest.mark.parametrize("sizes", [[1] * 141, [100] + [1] * 41, [11] * 12 + [9]], ids = ["ones", "prompt", "chunks"])
@pytest.mark.parametrize("rows", [1, 2])
def test_a_reply_reads_the_memory_of_one_pass(model, rows, sizes):
    ids = mx.random.randint(3, 97, (rows, 141))
    _same(_read(model, ids, model.make_cache(), sizes), _read(model, ids, model.make_cache(), [141]))


@pytest.mark.parametrize("side", ["left", "right"])
def test_padding_leaves_no_trace_in_the_memory(model, side):
    ar = pytest.importorskip("mlx_vlm.generate.ar")
    if not hasattr(language.PoolingCache, "prefix_cache_snapshot"):
        pytest.skip("this mlx-vlm cannot pad V4's rows")
    ids, lengths = mx.random.randint(3, 97, (3, 70)), [2, 23, 37]
    pads = [37 - length for length in lengths]
    batch = ar._make_cache(model, pads if side == "left" else [0] * 3)
    if side == "right":
        for entry in batch:
            entry.prepare(lengths = lengths, right_padding = pads)
    zeros = [mx.zeros((pad,), dtype = ids.dtype) for pad in pads]
    _read(model, mx.stack([mx.concatenate([zero, row[:n]] if side == "left" else [row[:n], zero])
                           for row, zero, n in zip(ids, zeros, lengths)]), batch, [9, 12, 16])
    if side == "right":
        for entry in batch:
            entry.finalize()
    got = _read(model, mx.stack([row[n:n + 30] for row, n in zip(ids, lengths)]), batch, [1] * 30)
    want = _read(model, ids, model.make_cache(), [70])
    for row, n in enumerate(lengths):
        _same(got[row], want[row, n:n + 30])


def test_rows_keep_their_memory_in_a_batch(model):
    rows = [mx.random.randint(3, 97, (1, 80)) for _ in range(3)]
    prompts, caches = [3, 32, 41], []
    for row, prompt in zip(rows, prompts):
        caches.append(model.make_cache())
        _read(model, row[:, :prompt], caches[-1], [prompt])
    batch = [CacheList.merge(list(layer)) if isinstance(layer[0], CacheList) else layer[0].merge(list(layer)) for layer in zip(*caches[:2])]
    late = [entry.merge([entry]) for entry in caches[2]]
    read = [[] for _ in rows]

    def step(cache, active, steps):
        for _ in range(steps):
            ids = mx.concatenate([rows[i][:, prompts[i]:prompts[i] + 1] for i in active])
            logits = model(ids, cache = cache).logits
            for at, i in enumerate(active):
                read[i].append(logits[at])
                prompts[i] += 1
            mx.eval(logits)

    step(batch, [0, 1], 7)
    for entry, other in zip(batch, late):
        entry.extend(other)
    step(batch, [0, 1, 2], 9)
    for entry in batch:
        entry.filter([0, 1, 2])
        entry.filter(mx.array([1, 2]))
    step(batch, [1, 2], 6)
    step([entry.extract(1) for entry in batch], [2], 6)
    for row, end, logits in zip(rows, prompts, read):
        _same(mx.concatenate(logits), _read(model, row[:, :end], model.make_cache(), [end])[0, end - len(logits):])


@pytest.mark.parametrize("kept", [0, 1, 5, 9])
def test_a_rejected_draft_leaves_no_trace_in_the_memory(model, kept):
    speculation = pytest.importorskip("mlx_vlm.speculative.cache_state")
    ids, draft = mx.random.randint(3, 97, (1, 70)), mx.random.randint(3, 97, (1, 9))
    cache = model.make_cache()
    _read(model, ids[:, :30], cache, [30])
    round_ = speculation.start_speculative_cache(cache, 9)
    _read(model, mx.concatenate([ids[:, 30:30 + kept], draft[:, kept:]], axis = 1), cache, [9])
    round_.commit(kept)
    _same(_read(model, ids[:, 30 + kept:], cache, [1] * (40 - kept)), _read(model, ids, model.make_cache(), [70])[:, 30 + kept:])


@pytest.mark.parametrize("kept", [[2, 7], [0, 9], [4, 3]])
def test_rows_of_a_batch_keep_different_parts_of_a_draft(model, kept):
    speculation = pytest.importorskip("mlx_vlm.speculative.cache_state")
    ids = mx.random.randint(3, 97, (2, 70))
    rows = [model.make_cache() for _ in kept]
    for row, cache in zip(ids, rows):
        _read(model, row[None, :30], cache, [30])
    batch = [CacheList.merge(list(layer)) if isinstance(layer[0], CacheList) else layer[0].merge(list(layer)) for layer in zip(*rows)]
    round_ = speculation.start_speculative_cache(batch, 9)
    _read(model, mx.stack([mx.concatenate([row[30:30 + n], 99 - row[30 + n:39]]) for row, n in zip(ids, kept)]), batch, [9])
    round_.commit(kept)
    rest = mx.stack([row[30 + n:60 + n] for row, n in zip(ids, kept)])
    got, want = _read(model, rest, batch, [1] * 30), _read(model, ids, model.make_cache(), [70])
    for row, n in enumerate(kept):
        _same(got[row], want[row, 30 + n:60 + n])


def test_what_is_kept_stays_small(model):
    ids, cache = mx.random.randint(3, 97, (1, 90)), model.make_cache()
    batch = [entry.merge([entry, entry]) for entry in model.make_cache()]
    for row, held in ((ids, cache), (mx.concatenate([ids, ids]), batch)):
        for part, size in ((row[:, :80], 9), (row[:, 80:81], 8), (row[:, 81:], 9)):
            _read(model, part, held, [part.shape[1]])
            assert [kept.keys.shape[2] for kept in held[1].caches[3:]] == [size]


def test_a_restored_state_keeps_its_memory(model):
    ids, cache = mx.random.randint(3, 97, (1, 60)), model.make_cache()
    _read(model, ids[:, :33], cache, [33])
    _same(_read(model, ids[:, 33:], _moved(cache, model.make_cache()), [1] * 27), _read(model, ids, model.make_cache(), [60])[:, 33:])


@pytest.mark.skipif(not hasattr(language.PoolingCache, "prefix_cache_snapshot"), reason = "this mlx-vlm has no cache snapshots")
def test_a_saved_prompt_keeps_its_memory(model):
    ids = mx.random.randint(3, 97, (1, 60))
    cache = model.make_cache()
    _read(model, ids[:, :32], cache, [32])
    leaves = lambda cache: [leaf for entry in cache for leaf in getattr(entry, "caches", (entry,))]
    saved = [leaf.prefix_cache_snapshot() for leaf in leaves(cache)]
    _read(model, ids[:, 32:], cache, [1] * 28)
    restored = model.make_cache()
    for leaf, snapshot in zip(leaves(restored), saved):
        leaf.prefix_cache_restore(snapshot)
    _same(_read(model, ids[:, 32:], restored, [1] * 28), _read(model, ids, model.make_cache(), [60])[:, 32:])


@pytest.mark.parametrize("length", [32, 33])
def test_a_state_saved_by_plain_mlx_vlm_reads_as_it_does_there(model, length):
    ids, plain = mx.random.randint(3, 97, (1, 60)), _plain(model.make_cache())
    _read(model, ids[:, :length], plain, [length])
    ours = _moved(plain, model.make_cache())
    assert mx.array_equal(*(_read(model, ids[:, length:], cache, [1] * (60 - length)) for cache in (ours, plain)))


def test_plain_mlx_vlm_never_misreads_a_state_saved_here(model):
    ids = mx.random.randint(3, 97, (1, 60))
    ours, plain = model.make_cache(), _plain(model.make_cache())
    for cache in (ours, plain):
        _read(model, ids[:, :32], cache, [32])
    moved = _moved(ours, _plain(model.make_cache()))
    assert mx.array_equal(*(_read(model, ids[:, 32:], cache, [1] * 28) for cache in (moved, plain)))
    _read(model, ids[:, 32:33], ours, [1])
    with pytest.raises(ValueError):
        _read(model, ids[:, 33:34], _moved(ours, _plain(model.make_cache())), [1])


def test_an_mlx_vlm_that_keeps_the_window_itself_is_left_alone(monkeypatch):
    stock = language.Compressor.__call__

    def repaired(self, x, pool_cache, offset):
        if pool_cache is None:
            return stock(self, x, None, offset)
        pool_cache.all = mx.concatenate([*([pool_cache.all] if hasattr(pool_cache, "all") else []), x], axis = 1)
        return stock(self, pool_cache.all, None, 0)

    monkeypatch.setattr(language.Compressor, "__call__", repaired)
    monkeypatch.setattr(language, "_unsloth_pool_overlap", False)
    before = language.LanguageModel.make_cache, language.SparseCompressedAttention.__call__
    loader._ensure_deepseek_v4_pool_overlap("deepseek_v4")
    assert before == (language.LanguageModel.make_cache, language.SparseCompressedAttention.__call__)
