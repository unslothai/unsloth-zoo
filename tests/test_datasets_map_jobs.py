# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Dataset.map(num_proc = N) pickles its function once, and every worker still gets its own copy."""

import os

import multiprocess
import pytest
from datasets import Dataset, arrow_dataset

from unsloth_zoo.temporary_patches import datasets_map_jobs

ROWS = 24


class Adder:
    """Stands in for a tokenizer: writes one line per pickling and keeps state."""

    def __init__(self, amount, log):
        self.amount, self.log, self.calls = amount, log, 0

    def __reduce__(self):
        with open(self.log, "a") as f:
            f.write(f"{os.getpid()}\n")
        return Adder, (self.amount, self.log)

    def __call__(self, row, extra = 0):
        self.calls += 1
        return {"y": row["x"] + self.amount + extra, "calls": self.calls}


@pytest.fixture
def patched(monkeypatch):
    if multiprocess.context._default_context._default_context._name != "fork":
        pytest.skip("workers that do not fork cannot import this test module")
    original = arrow_dataset.iflatmap_unordered
    original = getattr(original, "__wrapped__", original)
    monkeypatch.setattr(arrow_dataset, "iflatmap_unordered", original)

    def switch(on):
        monkeypatch.setattr(arrow_dataset, "iflatmap_unordered", original)
        if on:
            assert datasets_map_jobs.patch_datasets_map_jobs() is True
            assert datasets_map_jobs.patch_datasets_map_jobs() is None

    return switch


def _map(log, **kwargs):
    log.write_text("")
    # A fixed name leaves the cache name's own pickling out of the count.
    out = Dataset.from_dict({"x": list(range(ROWS))}).map(Adder(5, str(log)), new_fingerprint = "f", **kwargs)
    return out, len(log.read_text().split())


@pytest.mark.parametrize("num_proc", [2, 4])
def test_one_pickling_for_all_workers(patched, tmp_path, num_proc):
    results = {}
    for on in (False, True):
        patched(on)
        results[on] = _map(tmp_path / "log", num_proc = num_proc, fn_kwargs = {"extra": 1})
    assert results[False][1] == num_proc and results[True][1] == 1
    assert results[True][0].to_dict() == results[False][0].to_dict()
    assert results[True][0]["y"][:] == [x + 6 for x in range(ROWS)]


def test_each_job_gets_its_own_copy(patched, tmp_path):
    patched(True)
    out, _ = _map(tmp_path / "log", num_proc = 3)
    assert out["calls"][:] == list(range(1, ROWS // 3 + 1)) * 3


def test_batched_filter_and_rank(patched):
    data = Dataset.from_dict({"x": list(range(ROWS))})
    results = []
    for on in (False, True):
        patched(on)
        mapped = data.map(lambda b, i, r: {"y": [v * k for v, k in zip(b["x"], i)], "r": [r] * len(i)}, batched = True, with_indices = True, with_rank = True, num_proc = 2)
        kept = mapped.filter(lambda row: row["y"] % 2 == 0, num_proc = 2)
        results.append((mapped.to_dict(), kept.to_dict(), mapped._fingerprint, kept._fingerprint))
    assert results[0] == results[1] and len(results[0][1]["x"]) == ROWS // 2


class Stubborn:
    def __reduce__(self):
        raise TypeError("cannot pickle this one")

    def __call__(self, row):
        return row


def test_what_cannot_be_pickled_fails_as_before(patched):
    errors = []
    for on in (False, True):
        patched(on)
        with pytest.raises(TypeError) as error:
            Dataset.from_dict({"x": [1, 2]}).map(Stubborn(), num_proc = 2, new_fingerprint = "f")
        errors.append(str(error.value))
    assert errors[0] == errors[1] == "cannot pickle this one"


def test_an_error_inside_the_function_arrives(patched):
    patched(True)

    def bad(row):
        raise KeyError("my column")

    with pytest.raises(KeyError, match = "my column"):
        Dataset.from_dict({"x": [1, 2]}).map(bad, num_proc = 2)


def _share(pool, jobs):
    return list(datasets_map_jobs._share_common_arguments(pool, jobs))


def _unchanged(pool, jobs):
    return all(a is b for a, b in zip(_share(pool, jobs), jobs, strict = True))


def test_other_pools_and_jobs_pass_unchanged():
    jobs = [{"function": len, "rank": i} for i in range(2)]
    with multiprocess.Pool(1) as pool:
        assert _unchanged(pool, [{"shard": 1, "fpath": "a"}, {"shard": 2, "fpath": "b"}])
        assert _unchanged(pool, jobs[:1])
        assert _unchanged(pool, [{"function": len}, {"function": max}])
        assert not _unchanged(pool, jobs)
    assert _unchanged(object(), jobs)


def test_large_closures_are_not_shared(monkeypatch):
    data = os.urandom(1 << 20)
    function = lambda row: data
    jobs = [{"function": function, "rank": i} for i in range(2)]
    with multiprocess.Pool(1) as pool:
        assert not _unchanged(pool, jobs)
        monkeypatch.setattr(datasets_map_jobs, "_MAX_SHARED_BYTES", 1 << 19)
        assert _unchanged(pool, jobs)


def test_a_pipe_reaches_every_worker(patched):
    patched(True)
    reader, writer = multiprocess.Pipe(duplex = False)

    def send(row):
        writer.send(row["x"])
        return row

    Dataset.from_dict({"x": list(range(ROWS))}).map(send, num_proc = 3, new_fingerprint = "f")
    writer.close()
    received = []
    with pytest.raises(EOFError):
        while reader.poll(10):
            received.append(reader.recv())
    assert sorted(received) == list(range(ROWS))


def test_state_shared_with_a_transform(patched):
    results = []
    for on in (False, True):
        patched(on)
        seen = []

        def transform(batch):
            seen.append(1)
            return batch

        data = Dataset.from_dict({"x": list(range(ROWS))}).with_transform(transform)
        out = data.map(lambda row: {"seen": len(seen)}, num_proc = 2, new_fingerprint = "f")
        results.append(out.with_format(None)["seen"][:])
    assert results[0] == results[1] and max(results[0]) == ROWS // 2


def test_another_signature_is_left_alone(patched, monkeypatch):
    patched(False)

    def changed(pool, func, *, kwargs_iterable, timeout = None):
        pass

    monkeypatch.setattr(arrow_dataset, "iflatmap_unordered", changed)
    assert datasets_map_jobs.patch_datasets_map_jobs() is None
    assert arrow_dataset.iflatmap_unordered is changed


def test_workers_started_by_spawn_need_no_unsloth():
    jobs = [{"function": len, "rank": i} for i in range(2)]
    with multiprocess.get_context("spawn").Pool(1) as pool:
        shared = _share(pool, jobs)
    assert not any(a is b for a, b in zip(shared, jobs))
    from multiprocess.reduction import ForkingPickler
    data = [bytes(ForkingPickler.dumps(job)) for job in shared]
    assert not any(b"unsloth" in d for d in data)
    assert [ForkingPickler.loads(d) for d in data] == jobs


def test_switched_off(patched, monkeypatch):
    patched(False)
    monkeypatch.setenv("UNSLOTH_SHARED_MAP_JOBS", "0")
    before = arrow_dataset.iflatmap_unordered
    assert datasets_map_jobs.patch_datasets_map_jobs() is None
    assert arrow_dataset.iflatmap_unordered is before
