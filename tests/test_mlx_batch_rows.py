# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

import contextlib
import gc

import pytest

mx = pytest.importorskip("mlx.core")
from mlx_simulation import mlx_is_simulated

if mlx_is_simulated():
    pytest.skip("Requires native MLX", allow_module_level = True)
nn = pytest.importorskip("mlx.nn")
batch_rows = pytest.importorskip("unsloth_zoo.mlx.batch_rows")
loader = pytest.importorskip("unsloth_zoo.mlx.loader")
utils = pytest.importorskip("unsloth_zoo.mlx.utils")
from mlx.utils import tree_flatten, tree_unflatten  # noqa: E402

ROWS, DIMS = 4096, 256
NAME = "language_model.model.embed_tokens_per_layer"


class _Text(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.embed_tokens_per_layer = table


class _Model(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.language_model = nn.Module()
        self.language_model.model = _Text(table)

    @property
    def table(self):
        return self.language_model.model.embed_tokens_per_layer

    def __call__(self, ids):
        return self.table(ids)


@pytest.fixture(params = ["float", "4-bit"])
def model(request, tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_MLX_TRAIN_PLE_FROM_DISK", "1")
    table = nn.Embedding(ROWS, DIMS)
    table.weight = mx.random.normal((ROWS, DIMS), key = mx.random.key(0))
    if request.param == "4-bit":
        table = nn.QuantizedEmbedding.from_embedding(table, 64, 4)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {
        f"{NAME}.{name}": table[name] for name in ("weight", "scales", "biases") if name in table})
    model = _Model(table)
    model.freeze()
    model._src_path = str(tmp_path)
    mx.eval(model.parameters())
    return model


def _compiled(model, batches):
    """On some CPUs MLX rounds a 4-bit row differently when compiled."""
    step = mx.compile(lambda ids: model(ids), inputs = [model.state])
    rows = [step(ids) for ids in batches]
    mx.eval(rows)
    return rows


def test_eager_and_compiled_calls_see_the_same_rows(model):
    batches = [mx.array([[1, 5, 5, 4095], [0, 7, 9, 1]]), mx.array([[2, 3, 1000, 4095], [8, 8, 8, 0]])]
    expected, compiled = [model(ids) for ids in batches], _compiled(model, batches)
    mx.eval(expected)
    said = []
    with batch_rows.tables_on_disk(model, said.append) as moved:
        assert len(said) == 1 and "FROM_DISK=1 asks" in said[0] and "short of memory" not in said[0]
        assert moved.on_disk() and isinstance(model.table, batch_rows.BatchRowEmbedding)
        step = batch_rows.reads_batch_rows(model, mx.compile(lambda ids: model(ids), inputs = [model.state]))
        for ids, rows, compiled_rows in zip(batches * 2, expected * 2, compiled * 2):
            assert mx.array_equal(model(ids), rows).item()
            assert mx.array_equal(step(ids), compiled_rows).item()


def test_a_compiled_call_with_rows_nobody_read_is_not_silently_wrong(model):
    with batch_rows.tables_on_disk(model, lambda *_: None):
        step = mx.compile(lambda ids: model(ids), inputs = [model.state])
        assert mx.isnan(step(mx.array([[17]]))).any().item()


def test_the_table_leaves_memory_and_comes_back(model, monkeypatch):
    monkeypatch.setattr(batch_rows, "_HELD_ROWS", 8)
    table, expected = model.table, {name: mx.array(model.table[name]) for name in model.table.parameters()}
    mx.eval(expected)
    gc.collect()  # else a model of an earlier test can go while this one is measured
    size, before = sum(value.nbytes for value in expected.values()), mx.get_active_memory()
    with pytest.raises(KeyError):
        with batch_rows.tables_on_disk(model, lambda *_: None):
            mx.eval(model(mx.array([[1, 2, 3]])))
            assert before - mx.get_active_memory() > 0.8 * size
            raise KeyError  # a run that fails puts it back too
    assert model.table is table
    assert all(mx.array_equal(table[name], value).item() for name, value in expected.items())
    assert not model.trainable_parameters()["language_model"]["model"]["embed_tokens_per_layer"]


def test_gradients_pass_through_the_rows(model):
    scale, ids = mx.array(0.5), mx.array([[1, 2, 3]])
    loss = lambda scale: (model(ids) * scale).square().sum()  # noqa: E731
    expected = mx.grad(loss)(scale)
    mx.eval(expected)
    with batch_rows.tables_on_disk(model, lambda *_: None):
        assert mx.array_equal(mx.grad(loss)(scale), expected).item()


def test_a_table_that_was_trained_before_stays(model):
    name = "biases" if "biases" in model.table else "weight"
    model.table[name] = model.table[name].at[ROWS - 1].add(1.0)
    changed = mx.array(model.table[name])
    with batch_rows.tables_on_disk(model, lambda *_: None) as tables:
        assert not tables.on_disk()
    assert mx.array_equal(model.table[name], changed).item()


def test_tables_that_train_or_have_no_checkpoint_stay(model):
    model.table.unfreeze()
    with batch_rows.tables_on_disk(model) as tables:
        assert tables is None
    model.table.freeze()
    model._src_path = None
    with batch_rows.tables_on_disk(model) as tables:
        assert tables is None


GB = 10 ** 9


@pytest.fixture
def auto(model, monkeypatch):
    """`mac.peak`: what a step needed; `mac.swap`: what macOS wrote to swap during it."""
    from types import SimpleNamespace
    from unsloth_zoo.mlx import _memory

    mac = SimpleNamespace(peak = 0, swap = 0, total = 0, said = [])
    monkeypatch.setenv("UNSLOTH_MLX_TRAIN_PLE_FROM_DISK", "auto")
    monkeypatch.setattr(batch_rows, "_MIN_TABLE_BYTES", 1)
    monkeypatch.setattr(batch_rows, "_has_metal", lambda: True)
    monkeypatch.setattr(mx, "device_info", lambda *_: {"max_recommended_working_set_size": 4 * GB})
    monkeypatch.setattr(type(batch_rows._PEAK), "since_mark", lambda self: mac.peak)

    def swapped():
        mac.total += mac.swap
        return mac.total

    monkeypatch.setattr(_memory, "_swapped_bytes", swapped)
    return mac


def test_a_table_that_fits_is_never_read_from_disk(model, auto):
    table, auto.peak = model.table, 4 * GB
    with batch_rows.tables_on_disk(model, auto.said.append) as tables:
        for auto.swap in (GB, 0, GB, 0, GB, 0):  # another app takes memory now and then
            tables.after_step()
            assert model.table is table
    assert not auto.said


# GB swapped per step on a 7 GB M1 (Gemma 4 E2B 4-bit); the table is 1.32 GB.
@pytest.mark.parametrize("name, swap, moves", [
    ("1 x 512 tokens", (0.508, 0.0, 0.205, 0.115, 0.095, 0.0, 0.0), None),
    ("1 x 2048 tokens", (0.0,) * 6, None),
    ("2 x 2048 tokens", (0.982, 0.8, 0.622, 0.733, 0.551), 3),
    ("2 x 2048 tokens, second run", (0.597, 0.499, 0.349, 0.441, 0.408), 3),
])
def test_the_choice_on_a_7_gb_mac(model, auto, name, swap, moves):
    with batch_rows.tables_on_disk(model, auto.said.append) as tables:
        scale = tables.size / 1.32e9
        for number, amount in enumerate(swap, 1):
            auto.swap = amount * GB * scale
            tables.after_step()
            assert bool(tables.on_disk()) is (moves is not None and number >= moves), (name, number)


@pytest.mark.parametrize("trainer, moves", [("MLXTrainer", True), ("MLXDPOTrainer", True), ("MLXGRPOTrainer", False)])
def test_only_a_run_that_generates_its_batches_keeps_the_table_whatever_it_needs(model, auto, monkeypatch, trainer, moves):
    from unsloth_zoo.mlx import trainer as trainers

    cls = getattr(trainers, trainer)
    monkeypatch.setattr(cls, "distributed_world_size", 1)
    run = cls.__new__(cls)
    run.model, auto.peak = model, 5 * GB
    with run._tables_on_disk(auto.said.append) as tables:
        assert (tables is not None) is moves
        if moves:
            tables.after_step()
            assert tables.on_disk()
    monkeypatch.setenv("UNSLOTH_MLX_TRAIN_PLE_FROM_DISK", "1")
    with run._tables_on_disk(auto.said.append) as tables:
        assert tables.on_disk()


@pytest.mark.parametrize("peak, swap, steps", [(5 * GB, 0, 1), (3 * GB, GB, 3)])
def test_a_table_leaves_after_steps_that_needed_more_than_there_is(model, auto, peak, swap, steps):
    ids = mx.array([[1, 5, 4095], [0, 7, 1]])
    expected, = _compiled(model, [ids])
    with batch_rows.tables_on_disk(model, auto.said.append) as tables:
        step = batch_rows.reads_batch_rows(model, mx.compile(lambda ids: model(ids), inputs = [model.state]))
        auto.peak, auto.swap = peak, swap
        for number in range(1, 5):
            assert mx.array_equal(step(ids), expected).item()
            tables.after_step()
            assert bool(tables.on_disk()) is (number >= steps)
    assert len(auto.said) == 1 and "short of memory" in auto.said[0]


def test_a_slow_disk_gives_the_table_back_for_good(model, auto):
    table, auto.peak = model.table, 5 * GB
    with batch_rows.tables_on_disk(model, auto.said.append) as tables:
        tables.after_step()
        assert tables.on_disk()
        for _ in range(4):
            tables.read_s += 60
            tables.after_step()
        assert model.table is table and "slow" in auto.said[-1]
    assert len(auto.said) == 2


def test_a_whole_model_save_gets_the_table_and_an_adapter_save_does_not_need_it(model):
    from unsloth_zoo.mlx import utils

    table = model.table
    with batch_rows.tables_on_disk(model, lambda *_: None) as tables:
        utils.refuse_released_vision(model, "saving", whole_model = False)
        assert model.table is not table
        utils.refuse_released_vision(model, "saving")
        assert model.table is table
        tables.after_step()
        assert tables.on_disk()  # asked for, so the next step reads from disk again


@pytest.mark.parametrize("change", ["delete", "replace"])
def test_a_checkpoint_deleted_or_replaced_during_the_run_stays_readable(model, change):
    from pathlib import Path

    path, ids = Path(model._src_path) / "model.safetensors", mx.array([[3, 9]])
    expected = {name: mx.array(model.table[name]) for name in model.table.parameters()}
    rows = model(ids)
    mx.eval(expected, rows)
    with batch_rows.tables_on_disk(model, lambda *_: None):
        path.unlink()
        if change == "replace":
            path.write_bytes(b"something else")
        assert mx.array_equal(model(ids), rows).item()
    assert all(mx.array_equal(model.table[name], value).item() for name, value in expected.items())


def test_a_checkpoint_written_over_during_the_run_is_an_error_and_not_wrong_rows(model):
    import os
    from pathlib import Path

    path = Path(model._src_path) / "model.safetensors"
    with pytest.raises(RuntimeError, match = "was changed while"):
        with batch_rows.tables_on_disk(model, lambda *_: None):
            mx.eval(model(mx.array([[3, 9]])))
            with open(path, "r+b") as stream:
                stream.seek(-4096, os.SEEK_END)
                stream.write(bytes(4096))
            os.utime(path, ns = (1, 1))
            with pytest.raises(RuntimeError, match = "was changed while"):
                mx.eval(model(mx.array([[4000]])))


def test_a_disk_that_goes_away_is_named(model, monkeypatch):
    from unsloth_zoo.mlx import offload

    def gone(*_, **__):
        raise OSError(6, "Device not configured")

    with batch_rows.tables_on_disk(model, lambda *_: None):
        monkeypatch.setattr(offload, "read_ranges", gone)
        with pytest.raises(RuntimeError, match = "disk disconnected"):
            mx.eval(model(mx.array([[4000]])))


def test_rows_already_read_are_not_read_again(model):
    with batch_rows.tables_on_disk(model, lambda *_: None):
        reads, table = [], model.table
        read = table.disk._read
        object.__setattr__(table.disk, "_read", lambda shard, local, *rest: reads.append(len(local)) or read(shard, local, *rest))
        for batch in ([1, 2, 3], [3, 2, 1], [1, 2, 3, 4], [4, 5]):
            table.read(mx.array([batch]))
        assert sum(reads) == 5


def test_more_rows_than_fit_keep_those_of_the_batch(model, monkeypatch):
    monkeypatch.setattr(batch_rows, "_HELD_ROWS", 8)
    batches = [mx.array([list(range(start, start + count))]) for start, count in ((1, 5), (4, 6), (100, 6), (1, 40), (60, 3))]
    expected = _compiled(model, batches)
    with batch_rows.tables_on_disk(model, lambda *_: None):
        step = batch_rows.reads_batch_rows(model, mx.compile(lambda ids: model(ids), inputs = [model.state]))
        for ids, rows in zip(batches, expected):
            assert mx.array_equal(step(ids), rows).item()


class _Hasher(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.ngram_embedding = table

    def _ids(self, tokens):
        tokens = tokens.astype(mx.int64)
        before = mx.concatenate([mx.zeros((tokens.shape[0], 1), mx.int64), tokens[:, :-1]], axis = 1)
        return mx.stack([(tokens * (7 + 2 * k) + before * (31 + 6 * k)) % 1000 + 1000 * k for k in range(4)], axis = -1)

    def __call__(self, tokens, cache):
        rows = self.ngram_embedding(self._ids(tokens))
        return rows.reshape(*rows.shape[:-2], -1)


class ShardedEmbedding(nn.Module):
    def __init__(self):
        super().__init__()
        self.dims, self.shard_offsets = 64, (0, 1500, 4000)
        self.shards = [nn.Embedding(1500, 64), nn.Embedding(2500, 64)]
        for i, shard in enumerate(self.shards):
            shard.weight = mx.random.normal(shard.weight.shape, key = mx.random.key(i))

    def __call__(self, ids):
        first, second = (shard(mx.clip(ids - start, 0, shard.weight.shape[0] - 1)) for shard, start in zip(self.shards, (0, 1500)))
        return mx.where((ids < 1500)[..., None], first, second)


@pytest.fixture(params = ["float", "4-bit"])
def hashed(request, tmp_path, monkeypatch):
    monkeypatch.setattr(batch_rows, "_MIN_TABLE_BYTES", 1)
    monkeypatch.setattr(batch_rows, "_HELD_NGRAMS", 256)
    monkeypatch.setenv("UNSLOTH_MLX_TRAIN_PLE_FROM_DISK", "1")
    monkeypatch.setattr(mx, "set_wired_limit", lambda limit: 0)  # Metal refuses the limits of the Macs these tests pretend

    def build():
        model = nn.Module()
        model.language_model = nn.Module()
        model.language_model.model = _Hasher(ShardedEmbedding())
        if request.param == "4-bit":
            nn.quantize(model, 64, 4)
        return model

    kept, model, prefix = build(), build(), "language_model.model.ngram_embedding."
    weights = {name: value for name, value in tree_flatten(kept.parameters())}
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    lazy = mx.load(str(tmp_path / "model.safetensors"))
    model.update(tree_unflatten(list(lazy.items())))
    model.freeze()
    model._src_path = str(tmp_path)
    assert all(name.startswith(prefix) for name in weights)
    loader._leave_ngram_tables_unread(model, tmp_path)
    mx.eval(kept.parameters(), loader._resident_parameters(model))
    return model, kept, sum(value.nbytes for value in weights.values())


TOKENS = mx.array([[3, 9, 9, 250, 7], [1, 0, 77, 4000, 12]])


def _compiled_lookup(model):
    return mx.compile(lambda tokens: model.language_model.model(tokens, None), inputs = [model.state])


def test_an_ngram_table_trains_without_ever_being_in_memory(hashed):
    model, kept, size = hashed
    want, compiled = kept.language_model.model(TOKENS, None), _compiled_lookup(kept)
    mx.eval(want)
    gc.collect()
    before = mx.get_active_memory()
    with batch_rows.tables_on_disk(model, lambda *_: None) as tables:
        step = batch_rows.reads_batch_rows(model, _compiled_lookup(model))
        for tokens in (TOKENS, TOKENS[:, ::-1], TOKENS):
            assert mx.array_equal(step(tokens), compiled(tokens)).item()
        assert mx.array_equal(model.language_model.model(TOKENS, None), want).item()
        unread = _compiled_lookup(model)
        assert mx.isnan(unread(TOKENS + 400)).any().item()
        assert len(tables.on_disk()) == 1 and mx.get_active_memory() - before < 0.6 * size
    assert model._unsloth_unread_tables and mx.get_active_memory() - before < 0.6 * size


def test_more_ngram_rows_than_are_kept_leave_those_of_the_batch(hashed, monkeypatch):
    model, kept, _ = hashed
    compiled = _compiled_lookup(kept)
    monkeypatch.setattr(batch_rows, "_HELD_NGRAMS", 1024)
    with batch_rows.tables_on_disk(model, lambda *_: None):
        step = batch_rows.reads_batch_rows(model, _compiled_lookup(model))
        for key in range(12):
            tokens = mx.random.randint(0, 5000, (2, 60), key = mx.random.key(key))
            assert mx.array_equal(step(tokens), compiled(tokens)).item()
        assert model.language_model.model.ngram_embedding.held.size <= 1024


@pytest.mark.parametrize("setting, limit, stays", [("auto", 10 ** 12, False), ("auto", 1, True), ("0", 1, False), ("1", 10 ** 12, True)])
def test_an_unread_ngram_table_is_read_when_it_fits(hashed, monkeypatch, setting, limit, stays):
    model, kept, _ = hashed
    monkeypatch.setenv("UNSLOTH_MLX_TRAIN_PLE_FROM_DISK", setting)
    monkeypatch.setattr(batch_rows, "_has_metal", lambda: True)
    monkeypatch.setattr(mx, "device_info", lambda *_: {"max_recommended_working_set_size": limit})
    for generates in (False, True):
        with batch_rows.tables_on_disk(model, lambda *_: None, generates = generates):
            assert (type(model.language_model.model.ngram_embedding) is batch_rows.NgramRowEmbedding) is stays
    assert bool(model._unsloth_unread_tables) is stays
    assert (type(model.language_model.model.ngram_embedding) is ShardedEmbedding) is not stays
    assert mx.array_equal(model.language_model.model(TOKENS, None), kept.language_model.model(TOKENS, None)).item()


# Qwen4-35B-A3B 4-bit on an M5 Max, GB (held, trained): adapters on the experts (25.0, 15.7), or on the attention only (20.0, 0.3).
@pytest.mark.parametrize("mac, held, trained, stays", [
    (128, 25.0, 15.7, False), (96, 25.0, 15.7, False), (64, 25.0, 15.7, True), (64, 20.0, 0.3, False), (48, 20.0, 0.3, True), (36, 20.0, 0.3, True)])
def test_the_choice_counts_what_a_run_adds(monkeypatch, mac, held, trained, stays):
    from types import SimpleNamespace

    monkeypatch.setenv("UNSLOTH_MLX_TRAIN_PLE_FROM_DISK", "auto")
    monkeypatch.setattr(batch_rows, "_has_metal", lambda: True)
    monkeypatch.setattr(batch_rows, "_bytes", lambda module: 11.52 * GB)
    monkeypatch.setattr(mx, "device_info", lambda *_: {"max_recommended_working_set_size": 0.75 * mac * 2 ** 30})
    monkeypatch.setattr(mx, "get_active_memory", lambda: held * GB)
    table = SimpleNamespace(_unsloth_unread = {"read": False})
    assert batch_rows._stays_on_disk([table], batch_rows._STEP_SHARE, trained * GB) is stays


def test_a_probe_before_the_run_does_not_bring_the_table_into_memory(hashed, monkeypatch):
    model, kept, size = hashed
    monkeypatch.setenv("UNSLOTH_MLX_TRAIN_PLE_FROM_DISK", "auto")
    want = kept.language_model.model(TOKENS, None)
    mx.eval(want)
    gc.collect()
    before = mx.get_active_memory()
    assert mx.array_equal(loader._call_restoring_module_state(model, lambda: model.language_model.model(TOKENS, None)), want).item()
    assert mx.get_active_memory() - before < 0.3 * size and model._unsloth_unread_tables


@pytest.mark.parametrize("limit, stays", [(10 ** 12, False), (1, True)])
def test_a_longer_prompt_without_a_run_reads_a_table_that_fits(hashed, monkeypatch, limit, stays):
    model, kept, _ = hashed
    monkeypatch.setenv("UNSLOTH_MLX_TRAIN_PLE_FROM_DISK", "auto")
    monkeypatch.setattr(batch_rows, "_has_metal", lambda: True)
    monkeypatch.setattr(mx, "device_info", lambda *_: {"max_recommended_working_set_size": limit})
    prompt = mx.random.randint(0, 5000, (2, 200), key = mx.random.key(0))
    for _ in range(2):
        assert mx.array_equal(model.language_model.model(prompt, None), kept.language_model.model(prompt, None)).item()
        assert bool(model._unsloth_unread_tables) is stays


@pytest.mark.parametrize("limit, stays", [(10 ** 12, False), (1, True)])
def test_generation_reads_a_table_that_fits_before_it_starts(hashed, monkeypatch, limit, stays):
    model, *_ = hashed
    monkeypatch.setenv("UNSLOTH_MLX_TRAIN_PLE_FROM_DISK", "auto")
    monkeypatch.setattr(batch_rows, "_has_metal", lambda: True)
    monkeypatch.setattr(mx, "device_info", lambda *_: {"max_recommended_working_set_size": limit})
    from unsloth_zoo.mlx import generate, inference
    monkeypatch.setattr(inference, "inference_scopes", lambda model, *_, **__: contextlib.nullcontext(model))
    with generate.generation_mode(model):
        assert (type(model.language_model.model.ngram_embedding) is ShardedEmbedding) is not stays
    assert bool(model._unsloth_unread_tables) is stays


def test_a_table_that_trains_is_read(hashed):
    model, *_ = hashed
    model.language_model.model.ngram_embedding.shards[0].unfreeze()
    with batch_rows.tables_on_disk(model, lambda *_: None):
        assert type(model.language_model.model.ngram_embedding) is ShardedEmbedding and not model._unsloth_unread_tables


def test_a_whole_model_save_reads_an_unread_ngram_table(hashed):
    model, kept, _ = hashed
    with batch_rows.tables_on_disk(model, lambda *_: None):
        utils.refuse_released_vision(model, "saving", whole_model = False)
        assert model._unsloth_unread_tables
        utils.refuse_released_vision(model, "saving")
        assert not model._unsloth_unread_tables
        assert all(mx.array_equal(value, dict(tree_flatten(model.parameters()))[name]).item()
                   for name, value in tree_flatten(kept.parameters()))


@pytest.mark.parametrize("dequantize", [False, True])
@pytest.mark.parametrize("same_folder", [False, True])
def test_after_a_whole_model_save_the_table_is_out_of_memory_again(hashed, tmp_path, monkeypatch, same_folder, dequantize):
    model, kept, size = hashed
    gc.collect()
    before = mx.get_active_memory()
    with batch_rows.tables_on_disk(model, lambda *_: None) as run:
        step = batch_rows.reads_batch_rows(model, _compiled_lookup(model))
        written = []

        def write(model, *_):
            assert mx.get_active_memory() - before > 0.9 * size and not run.on_disk()
            written.append(all(mx.array_equal(value, dict(tree_flatten(model.parameters()))[name]).item()
                               for name, value in tree_flatten(kept.parameters())))

        monkeypatch.setattr(utils, "_write_merged_model", write)
        utils.save_merged_model(model, None, tmp_path if same_folder else tmp_path / "other", dequantize)
        assert written == [True]
        assert bool(run.on_disk()) is bool(model._unsloth_unread_tables) is not same_folder
        assert mx.array_equal(step(TOKENS), _compiled_lookup(kept)(TOKENS)).item()
        gc.collect()
        assert (mx.get_active_memory() - before < 0.6 * size) is not same_folder


def test_an_unread_table_follows_the_dtype_the_load_converts_to(hashed, tmp_path, monkeypatch):
    model, kept, _ = hashed
    for one in (model, kept):
        loader._convert_mlx_dtype(one, mx.float16)
    want = kept.language_model.model(TOKENS, None)
    assert mx.array_equal(model.language_model.model(TOKENS, None), want).item() and model._unsloth_unread_tables
    with batch_rows.tables_on_disk(model, lambda *_: None) as run:
        step = batch_rows.reads_batch_rows(model, _compiled_lookup(model))
        got, compiled = step(TOKENS), _compiled_lookup(kept)(TOKENS)
        assert run.on_disk() and got.dtype == want.dtype == mx.float16 and mx.array_equal(got, compiled).item()
        monkeypatch.setattr(utils, "_write_merged_model", lambda *_: None)
        utils.save_merged_model(model, None, tmp_path / "other")
        assert run.on_disk() and mx.array_equal(step(TOKENS), compiled).item()
    for (_, value), (_, expected) in zip(tree_flatten(model.parameters()), tree_flatten(kept.parameters())):
        assert value.dtype == expected.dtype and mx.array_equal(value, expected).item()


def test_an_unread_table_that_no_longer_matches_its_checkpoint_is_read(hashed):
    model, kept, _ = hashed
    for one in (model, kept):
        for shard in one.language_model.model.ngram_embedding.shards:
            shard.weight = mx.concatenate([shard.weight, shard.weight[:1]])
    assert mx.array_equal(model.language_model.model(TOKENS, None), kept.language_model.model(TOKENS, None)).item()
    assert not model._unsloth_unread_tables


@pytest.fixture
def too_large(model, monkeypatch, tmp_path):
    """The table is in one tensor that Metal could not hold: any mx.eval of it fails, as there."""
    limit = model.table.weight.nbytes - 1
    monkeypatch.setenv("UNSLOTH_MLX_TRAIN_PLE_FROM_DISK", "0")  # not a matter of choice then
    monkeypatch.setattr(batch_rows, "_has_metal", lambda: True)
    monkeypatch.setattr(batch_rows, "_MIN_TABLE_BYTES", 1)
    monkeypatch.setattr(batch_rows, "_COPIED_BYTES", limit // 4)
    monkeypatch.setattr(batch_rows, "_HELD_ROWS", 16)
    monkeypatch.setattr(mx, "device_info", lambda *_: {"max_recommended_working_set_size": 10 ** 12, "max_buffer_length": limit})
    kept = {name: mx.array(value) for name, value in model.table.items()}
    mx.eval(kept)
    for name, value in mx.load(str(tmp_path / "model.safetensors")).items():
        model.table[name.rpartition(".")[2]] = value
    real = mx.eval

    def limited(*args):
        assert all(value.nbytes <= limit for _, value in tree_flatten(args) if isinstance(value, mx.array)), "over the largest buffer"
        return real(*args)

    monkeypatch.setattr(mx, "eval", limited)
    model._unsloth_unread_tables = batch_rows.leave_ngram_tables(model, tmp_path)
    return model, kept


def test_a_table_over_the_largest_buffer_is_only_read_by_rows(too_large):
    model, kept = too_large
    ids = mx.array([[1, 5, 4095], [0, 7, 1]])
    table = nn.QuantizedEmbedding(ROWS, DIMS) if "scales" in kept else nn.Embedding(ROWS, DIMS)
    table.update(kept)
    want = table(ids)
    assert model._unsloth_unread_tables == {NAME} == set(batch_rows.tables_over_the_buffer_limit(model))
    assert mx.array_equal(model(ids), want).item()
    loader.read_unread_weights(model)  # what a save asks for
    assert model._unsloth_unread_tables == {NAME}
    said = []
    with batch_rows.tables_on_disk(model, said.append, generates = True):
        assert "single buffer" in said[0] and mx.array_equal(model(ids), want).item()
    for name, rows in batch_rows.rows_to_save(model).items():
        parts = list(rows())
        assert (len(parts) > 1 or not name.endswith("weight")) and mx.array_equal(mx.concatenate(parts), kept[name.rpartition(".")[2]]).item()


def _save_over_its_checkpoint(model, folder, rows):
    with utils._mlx_module_state_restored(list(model.modules())):
        utils._save_model_files(folder, model, rows)


def test_a_table_over_the_largest_buffer_can_be_saved_over_its_own_checkpoint(too_large, tmp_path):
    model, kept = too_large
    ids = mx.array([[1, 5, 4095], [0, 7, 1]])
    table = nn.QuantizedEmbedding(ROWS, DIMS) if "scales" in kept else nn.Embedding(ROWS, DIMS)
    table.update(kept)
    _save_over_its_checkpoint(model, tmp_path, batch_rows.rows_to_save(model))
    saved = mx.load(str(tmp_path / "model.safetensors"))
    assert all(mx.array_equal(saved[f"{NAME}.{name}"], value).item() for name, value in kept.items())
    assert mx.array_equal(model(ids), table(ids)).item() and not list(tmp_path.glob("*.tmp*"))


def test_a_save_over_the_checkpoint_that_fails_leaves_it_whole(too_large, tmp_path):
    model, _ = too_large
    before = (tmp_path / "model.safetensors").read_bytes()

    def full():
        yield mx.zeros((1, 1))
        raise OSError("No space left on device")

    with pytest.raises(OSError, match = "No space"):
        _save_over_its_checkpoint(model, tmp_path, dict.fromkeys(batch_rows.rows_to_save(model), full))
    assert (tmp_path / "model.safetensors").read_bytes() == before and not list(tmp_path.glob("*.tmp*"))


@pytest.mark.parametrize("same_folder", [False, True])
def test_a_save_during_a_run_leaves_a_table_over_the_largest_buffer_on_disk(too_large, tmp_path, monkeypatch, same_folder):
    model, kept = too_large
    table = nn.QuantizedEmbedding(ROWS, DIMS) if "scales" in kept else nn.Embedding(ROWS, DIMS)
    table.update(kept)
    (tmp_path / "other").mkdir()
    ids, other = mx.array([[1, 5, 4095]]), mx.array([[7, 2, 9]])
    monkeypatch.setattr(utils, "_write_merged_model", lambda model, _, path, *__: _save_over_its_checkpoint(model, path, batch_rows.rows_to_save(model)))
    with batch_rows.tables_on_disk(model, lambda *_: None) as run:
        step = batch_rows.reads_batch_rows(model, mx.compile(lambda ids: model(ids), inputs = [model.state]))
        assert mx.allclose(step(ids), table(ids)).item()
        utils.save_merged_model(model, None, tmp_path if same_folder else tmp_path / "other")
        assert run.on_disk() and isinstance(model.table, batch_rows.BatchRowEmbedding)
        assert mx.allclose(step(other), table(other)).item()


def test_a_peft_adapter_attaches_beside_a_table_over_the_largest_buffer(too_large, tmp_path):
    model, _ = too_large
    model.language_model.model.q_proj = nn.Linear(8, 8, bias = False)
    (tmp_path / "adapter").mkdir()
    path = "base_model.model.language_model.model.q_proj"
    mx.save_safetensors(str(tmp_path / "adapter" / "adapter_model.safetensors"),
                        {f"{path}.lora_A.weight": mx.ones((2, 8)), f"{path}.lora_B.weight": mx.ones((8, 2))})
    cfg = {"peft_type": "LORA", "r": 2, "lora_alpha": 2, "target_modules": ["q_proj"]}
    assert utils.attach_and_bind_peft_adapter(model, str(tmp_path / "adapter"), cfg) == 1
    assert model._unsloth_unread_tables == {NAME}
