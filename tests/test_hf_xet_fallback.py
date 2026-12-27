# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import errno
import json
import math
import pathlib
import os
import subprocess
import sys
import threading
import time
import types as _types
from pathlib import Path

import pytest

import huggingface_hub
from huggingface_hub import constants as hf_constants

from unsloth_zoo_downloads import hf_cache_state as hcs
from unsloth_zoo_downloads import hf_xet_fallback as xf

# Real prep impl, captured before the autouse fixture stubs the module attribute.
_REAL_DEFAULT_PREPARE = xf._default_prepare_for_http


REPO = "ztest/xet-watchdog"


@pytest.fixture
def hf_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path))
    return tmp_path


def _supervised_child(monkeypatch, *partials: str) -> int:
    """os.getpid() is surely alive; a made-up pid may be a live process and skew the watchdog."""
    monkeypatch.setattr(xf, "_child_open_incomplete_blobs", lambda _pid: set(partials))
    return os.getpid()


def _blobs_dir(root: Path, repo_id: str = REPO) -> Path:
    d = root / f"models--{repo_id.replace('/', '--')}" / "blobs"
    d.mkdir(parents = True, exist_ok = True)
    return d


def _wait(predicate, timeout: float = 2.0, step: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def _watch_while_growing(
    grown: Path, **watchdog_kwargs
) -> "tuple[list[str], float, float, list[int]]":
    """The longest write gap tells a starved grower from a real stall (issue 1349)."""
    grow_stop = threading.Event()
    writes: list[float] = []

    sizes: list[int] = []

    # Append like downloads, not O_TRUNC, which made the watchdog falsely fire on CI (1367).
    def _grow():
        with open(grown, "ab") as out:
            while not grow_stop.wait(0.05):
                out.write(os.urandom(4096))
                out.flush()
                os.fsync(out.fileno())
                writes.append(time.monotonic())
                sizes.append(xf.blob_bytes_present(grown))

    grower = threading.Thread(target = _grow, daemon = True)
    grower.start()

    stall_timeout = 1.5
    calls: list[str] = []
    started = time.monotonic()
    before = set(threading.enumerate())
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append, interval = 0.05, stall_timeout = stall_timeout,
        **watchdog_kwargs,
    )
    watchdog = [t for t in threading.enumerate() if t not in before and t.name == "hf-xet-watchdog"]
    assert len(watchdog) == 1, f"expected one new watchdog thread, found {watchdog}"
    try:
        time.sleep(stall_timeout + 0.5)
    finally:
        stop.set()
        # Join before the stop timestamp: a callback can land after the signal.
        watchdog[0].join(timeout = 10)
        stopped = time.monotonic()
        grow_stop.set()
        grower.join(timeout = 5)
    assert not watchdog[0].is_alive(), "the watchdog thread did not stop"
    marks = [started] + [w for w in writes if w < stopped] + [stopped]
    gap = max(b - a for a, b in zip(marks, marks[1:]))
    return calls, gap, stall_timeout, sizes


def test_constant_incomplete_fires_stall(hf_cache):
    blobs = _blobs_dir(hf_cache)
    (blobs / "deadbeef.incomplete").write_bytes(b"\0" * 1024)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append, interval = 0.05, stall_timeout = 0.3
    )
    try:
        assert _wait(
            lambda: len(calls) >= 1, timeout = 3.0
        ), "watchdog never fired on a constant-size .incomplete"
    finally:
        stop.set()
    assert "stalled" in calls[0].lower()


def test_growing_incomplete_never_stalls(hf_cache):
    blobs = _blobs_dir(hf_cache)
    part = blobs / "growing.incomplete"
    part.write_bytes(b"\0" * 1024)

    calls, gap, stall_timeout, sizes = _watch_while_growing(part)
    assert gap < stall_timeout, (
        f"the partial went {gap:.2f}s without growing, so this run never tested the claim"
    )
    assert calls == [], (
        f"watchdog fired despite continuous progress; its size reader saw {len(set(sizes))} "
        f"distinct values over {len(sizes)} writes"
    )


def test_no_incomplete_never_stalls(hf_cache):
    blobs = _blobs_dir(hf_cache)
    (blobs / "finalized_blob").write_bytes(b"\0" * 4096)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append, interval = 0.05, stall_timeout = 0.5
    )
    try:
        time.sleep(0.8)
        assert calls == [], "watchdog fired with no active .incomplete"
    finally:
        stop.set()


def test_transient_unmeasurable_tick_is_progress(hf_cache, monkeypatch):
    seq = {"n": 0}
    frozen = (2048, True)
    # The watchdog phases clocks on active partial bytes, so a real partial is needed.
    (_blobs_dir(hf_cache) / "frozen.incomplete").write_bytes(b"\0" * 2048)

    def fake_state(*args, **kwargs):
        seq["n"] += 1
        return None if seq["n"] <= 8 else frozen

    monkeypatch.setattr(xf, "get_hf_download_state", fake_state)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append, interval = 0.05, stall_timeout = 0.3,
    )
    try:
        time.sleep(0.3)
        assert calls == [], "watchdog fired during a transient-unmeasurable window"
        assert _wait(lambda: len(calls) >= 1, timeout = 3.0), "stall never fired after state recovered"
    finally:
        stop.set()


def test_stall_fires_at_most_once(hf_cache):
    blobs = _blobs_dir(hf_cache)
    (blobs / "frozen.incomplete").write_bytes(b"\0" * 2048)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append, interval = 0.05, stall_timeout = 0.2
    )
    try:
        assert _wait(lambda: len(calls) >= 1, timeout = 3.0)
        time.sleep(0.6)
        assert len(calls) == 1, f"on_stall fired {len(calls)} times, expected exactly 1"
    finally:
        stop.set()


def test_file_watchdog_scopes_to_child_partial(hf_cache):
    blobs = _blobs_dir(hf_cache)
    sibling = blobs / "sibling.incomplete"
    sibling.write_bytes(b"\0" * 1024)
    baseline = {"sibling.incomplete"}

    grow_stop = threading.Event()

    def _grow():
        size = 1024
        while not grow_stop.wait(0.05):
            size += 4096
            sibling.write_bytes(b"\0" * size)

    grower = threading.Thread(target = _grow, daemon = True)
    grower.start()

    (blobs / "child.incomplete").write_bytes(b"\0" * 2048)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append, interval = 0.05, stall_timeout = 0.3,
        watch_new_partials_only = True, baseline_incomplete_blobs = baseline,
    )
    try:
        assert _wait(lambda: len(calls) >= 1, timeout = 3.0), (
            "file watchdog never fired: a growing sibling partial masked the stalled child"
        )
    finally:
        stop.set()
        grow_stop.set()


def test_repo_wide_watchdog_is_masked_by_sibling(hf_cache):
    """The repo-wide measure sums every blob, so a growing sibling resets the timer."""
    blobs = _blobs_dir(hf_cache)
    sibling = blobs / "sibling.incomplete"
    sibling.write_bytes(b"\0" * 1024)
    (blobs / "child.incomplete").write_bytes(b"\0" * 2048)

    calls, gap, stall_timeout, sizes = _watch_while_growing(sibling)
    assert gap < stall_timeout, (
        f"the sibling went {gap:.2f}s without growing, so this run never tested the claim"
    )
    assert calls == [], (
        f"repo-wide watchdog should be reset by the growing sibling; its size reader saw "
        f"{len(set(sizes))} distinct values over {len(sizes)} writes"
    )


def test_file_watchdog_ignores_baseline_only_partials(hf_cache):
    blobs = _blobs_dir(hf_cache)
    (blobs / "sibling.incomplete").write_bytes(b"\0" * 4096)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append, interval = 0.05, stall_timeout = 0.5,
        watch_new_partials_only = True, baseline_incomplete_blobs = {"sibling.incomplete"},
    )
    try:
        time.sleep(0.8)
        assert calls == [], "file watchdog fired on a baseline sibling partial it must ignore"
    finally:
        stop.set()


def _spawn_holding_open(path: Path) -> "subprocess.Popen":
    code = (
        "import sys, time\n"
        "f = open(sys.argv[1], 'r+b')\n"
        "sys.stdout.write('ok'); sys.stdout.flush()\n"
        "time.sleep(30)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code, str(path)], stdout = subprocess.PIPE
    )
    assert proc.stdout.read(2) == b"ok"
    return proc


def test_file_watchdog_detects_resumed_baseline_partial(hf_cache):
    blobs = _blobs_dir(hf_cache)
    partial = blobs / "resumed.incomplete"
    partial.write_bytes(b"\0" * 4096)
    baseline = {"resumed.incomplete"}

    child = _spawn_holding_open(partial)
    try:
        calls: list[str] = []
        stop = xf.start_watchdog(
            repo_ids = [REPO], on_stall = calls.append, interval = 0.05, stall_timeout = 0.3,
            watch_new_partials_only = True, baseline_incomplete_blobs = baseline,
            child_pid = child.pid,
        )
        try:
            assert _wait(lambda: len(calls) >= 1, timeout = 3.0), (
                "watchdog did not fire on a hung resume of a baseline partial"
            )
        finally:
            stop.set()
    finally:
        child.terminate()
        child.wait(timeout = 5)


def test_file_watchdog_resumed_partial_fires_without_pid_ownership(hf_cache, monkeypatch):
    blobs = _blobs_dir(hf_cache)
    (blobs / "resumed.incomplete").write_bytes(b"\0" * 4096)
    monkeypatch.setattr(xf, "_child_open_incomplete_blobs", lambda pid: None)
    monkeypatch.setattr(xf, "_windows_pids_using", lambda path: None)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append, interval = 0.05, stall_timeout = 0.3,
        watch_new_partials_only = True, baseline_incomplete_blobs = {"resumed.incomplete"},
        child_pid = 4242,   # Non-None, but inspection gives None: repo-wide fallback.
    )
    try:
        assert _wait(lambda: len(calls) >= 1, timeout = 3.0), (
            "watchdog never fired on a resumed baseline partial when pid ownership is unavailable"
        )
    finally:
        stop.set()


def test_file_watchdog_pid_scope_ignores_unowned_sibling(hf_cache):
    blobs = _blobs_dir(hf_cache)
    owned_partial = blobs / "owned.incomplete"
    owned_partial.write_bytes(b"\0" * 2048)
    sibling = blobs / "sibling.incomplete"
    sibling.write_bytes(b"\0" * 1024)

    grow_stop = threading.Event()

    def _grow():
        size = 1024
        while not grow_stop.wait(0.05):
            size += 4096
            sibling.write_bytes(b"\0" * size)

    grower = threading.Thread(target = _grow, daemon = True)
    grower.start()

    child = _spawn_holding_open(owned_partial)
    try:
        calls: list[str] = []
        stop = xf.start_watchdog(
            repo_ids = [REPO], on_stall = calls.append, interval = 0.05, stall_timeout = 0.3,
            watch_new_partials_only = True, baseline_incomplete_blobs = set(),
            child_pid = child.pid,
        )
        try:
            assert _wait(lambda: len(calls) >= 1, timeout = 3.0), (
                "pid-scoped watchdog never fired: an unowned growing sibling masked the stall"
            )
        finally:
            stop.set()
    finally:
        grow_stop.set()
        child.terminate()
        child.wait(timeout = 5)


def test_file_watchdog_empty_open_set_ignores_sibling(hf_cache, monkeypatch):
    """An empty open set means the child owns no partial yet, so a stalled sibling must not fire."""
    blobs = _blobs_dir(hf_cache)
    (blobs / "sibling.incomplete").write_bytes(b"\0" * 4096)
    monkeypatch.setattr(xf, "_child_open_incomplete_blobs", lambda pid: set())

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append, interval = 0.05, stall_timeout = 0.5,
        watch_new_partials_only = True, baseline_incomplete_blobs = set(),
        child_pid = 4242,   # non-None so the precise child-open path is taken
    )
    try:
        time.sleep(0.8)
        assert calls == [], "watchdog falsely fired on a sibling partial the child does not own"
    finally:
        stop.set()


def test_get_state_empty_cache(hf_cache):
    assert xf.get_hf_download_state([REPO]) == (0, False)


def test_get_state_absent_cache_root(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path / "no-such-cache"))
    assert xf.get_hf_download_state([REPO]) == (0, False)


def test_get_state_skips_local_paths(hf_cache):
    assert xf.get_hf_download_state(
        ["/abs/path", "./rel", "~user", "c:\\x", "c:/x"]
    ) == (0, False)


def test_get_state_sparse_aware(hf_cache):
    blobs = _blobs_dir(hf_cache)
    sparse = blobs / "sparse.incomplete"
    with open(sparse, "wb") as f:
        f.truncate(64 * 1024 * 1024)
    st = sparse.stat()
    if getattr(st, "st_blocks", 0) == 0:
        pytest.skip("filesystem does not report st_blocks; sparse accounting unavailable")
    total, has_incomplete = xf.get_hf_download_state([REPO])
    assert has_incomplete is True
    assert total < st.st_size, "sparse partial counted at apparent size, not allocated blocks"


def test_blob_bytes_present_zero_blocks_is_zero(tmp_path):
    p = tmp_path / "sparse.incomplete"
    with open(p, "wb") as f:
        f.truncate(8 * 1024 * 1024)
    st = p.stat()
    if getattr(st, "st_blocks", None) is None:
        pytest.skip("st_blocks not reported on this platform")
    if st.st_blocks != 0:
        pytest.skip("filesystem pre-allocated blocks for the sparse file")
    assert hcs.blob_bytes_present(p) == 0


def test_custom_cache_dir_is_watched_and_cleaned(tmp_path, monkeypatch):
    default_cache = tmp_path / "default"
    custom_cache = tmp_path / "custom"
    default_cache.mkdir()
    custom_cache.mkdir()
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(default_cache))

    blobs = custom_cache / f"models--{REPO.replace('/', '--')}" / "blobs"
    blobs.mkdir(parents = True)
    partial = blobs / "stalled.incomplete"
    partial.write_bytes(b"partial-bytes")

    assert xf.get_hf_download_state([REPO]) == (0, False)
    total, has_incomplete = xf.get_hf_download_state([REPO], cache_dir = str(custom_cache))
    assert has_incomplete is True and total > 0

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append, cache_dir = str(custom_cache),
        interval = 0.05, stall_timeout = 0.3,
    )
    try:
        assert _wait(lambda: len(calls) >= 1, timeout = 3.0), "watchdog ignored the custom cache_dir"
    finally:
        stop.set()

    # The autouse fixture stubs the purge; age the partial past grace so it reads stalled.
    old = time.time() - 600
    os.utime(partial, (old, old))
    _REAL_DEFAULT_PREPARE("model", REPO, cache_dir = str(custom_cache))
    assert not partial.exists()


def test_prepare_for_http_clears_broken_snapshot_symlink(tmp_path):
    """A broken snapshot symlink reads as incomplete, so HTTP prep must clear it."""
    repo = "ztest/broken-symlink"
    repo_dir = tmp_path / f"models--{repo.replace('/', '--')}"
    snap = repo_dir / "snapshots" / "abc123"
    snap.mkdir(parents = True)
    link = snap / "model.safetensors"
    link.symlink_to(repo_dir / "blobs" / "missing-blob")
    assert link.is_symlink() and not link.exists()

    assert xf.get_hf_download_state([repo], cache_dir = str(tmp_path)) == (0, True)

    _REAL_DEFAULT_PREPARE("model", repo, cache_dir = str(tmp_path))

    assert not link.is_symlink(), "broken snapshot symlink not cleared by HTTP prep"
    assert xf.get_hf_download_state([repo], cache_dir = str(tmp_path)) == (0, False)


def test_prepare_for_http_spares_concurrent_sibling_active_symlink(tmp_path):
    repo = "ztest/concurrent"
    repo_dir = tmp_path / f"models--{repo.replace('/', '--')}"
    blobs = repo_dir / "blobs"
    snap = repo_dir / "snapshots" / "sha"
    blobs.mkdir(parents = True)
    snap.mkdir(parents = True)

    active_partner = blobs / "activehash.incomplete"
    active_partner.write_bytes(b"active")
    sibling_link = snap / "active.safetensors"
    sibling_link.symlink_to(blobs / "activehash")

    stale_link = snap / "stale.safetensors"
    stale_link.symlink_to(blobs / "stalehash")

    _REAL_DEFAULT_PREPARE("model", repo, cache_dir = str(tmp_path), active_grace = 180)

    assert sibling_link.is_symlink(), "active sibling's dangling symlink must be preserved"
    assert not stale_link.is_symlink(), "our own stale dangling symlink must still be cleared"


def test_snapshot_dir_has_broken_symlinks_unit(tmp_path):
    snap = tmp_path / "snapshots" / "sha"
    snap.mkdir(parents = True)
    good = snap / "config.json"
    good.write_text("{}")
    assert hcs.snapshot_dir_has_broken_symlinks(snap) is False
    (snap / "model.safetensors").symlink_to(tmp_path / "blobs" / "missing")
    assert hcs.snapshot_dir_has_broken_symlinks(snap) is True


def test_broken_older_snapshot_detected_when_newer_is_clean(tmp_path):
    repo = "ztest/two-snaps"
    repo_dir = tmp_path / f"models--{repo.replace('/', '--')}"
    old = repo_dir / "snapshots" / "oldsha"
    new = repo_dir / "snapshots" / "newsha"
    old.mkdir(parents = True)
    new.mkdir(parents = True)
    (old / "model.safetensors").symlink_to(repo_dir / "blobs" / "missing")
    (new / "config.json").write_text("{}")
    # Make the clean snapshot newest by mtime so a latest-only check would pass.
    os.utime(new, (time.time() + 10, time.time() + 10))
    assert xf.get_hf_download_state([repo], cache_dir = str(tmp_path)) == (0, True)


def test_snapshot_fast_path_rejects_broken_requested_revision(tmp_path, monkeypatch):
    snap = tmp_path / "snapshots" / "oldsha"
    snap.mkdir(parents = True)
    (snap / "model.safetensors").symlink_to(tmp_path / "blobs" / "missing")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    # The cache root is empty, so only the per-revision check can catch it.
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path / "empty-cache"))
    fake = _install(monkeypatch, [("ok", "/cache/snap-fresh")])
    out = xf.snapshot_download_with_xet_fallback(DL_REPO, token = None)
    assert out == "/cache/snap-fresh", "fast path returned a broken requested revision"
    assert len(fake.calls) == 1


def test_prepare_for_http_clears_broken_symlink_in_older_snapshot(tmp_path):
    repo = "ztest/old-broken"
    repo_dir = tmp_path / f"models--{repo.replace('/', '--')}"
    old = repo_dir / "snapshots" / "oldsha"
    new = repo_dir / "snapshots" / "newsha"
    old.mkdir(parents = True)
    new.mkdir(parents = True)
    link = old / "model.safetensors"
    link.symlink_to(repo_dir / "blobs" / "missing")
    (new / "config.json").write_text("{}")
    os.utime(new, (time.time() + 10, time.time() + 10))

    assert xf.get_hf_download_state([repo], cache_dir = str(tmp_path)) == (0, True)
    _REAL_DEFAULT_PREPARE("model", repo, cache_dir = str(tmp_path))
    assert not link.is_symlink(), "broken symlink in older snapshot not cleared"
    assert xf.get_hf_download_state([repo], cache_dir = str(tmp_path)) == (0, False)


def test_prepare_for_http_preserves_case_colliding_repo(tmp_path):
    upper = tmp_path / "models--Org--Repo" / "blobs"
    lower = tmp_path / "models--org--repo" / "blobs"
    upper.mkdir(parents = True)
    lower.mkdir(parents = True)
    if upper.parent.resolve() == lower.parent.resolve():
        pytest.skip("case-insensitive filesystem; cannot collide cache dirs")
    upper_partial = upper / "a.incomplete"
    lower_partial = lower / "b.incomplete"
    upper_partial.write_bytes(b"x")
    lower_partial.write_bytes(b"y")
    # Age both past the grace; lower is spared by repo attribution, not mtime.
    old = time.time() - 600
    os.utime(upper_partial, (old, old))
    os.utime(lower_partial, (old, old))

    _REAL_DEFAULT_PREPARE("model", "Org/Repo", cache_dir = str(tmp_path))

    assert not upper_partial.exists(), "exact-case partial should be purged"
    assert lower_partial.exists(), "case-colliding repo's partial must be preserved"


def test_repo_type_none_resolves_model_cache(hf_cache):
    blobs = _blobs_dir(hf_cache)
    (blobs / "x.incomplete").write_bytes(b"abc")

    model_state = xf.get_hf_download_state([REPO], repo_type = "model")
    none_state = xf.get_hf_download_state([REPO], repo_type = None)
    assert model_state == none_state
    assert none_state[1] is True and none_state[0] > 0


def test_state_ignores_case_colliding_repo_partial(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path))
    exact = tmp_path / "models--Org--Repo" / "blobs"
    other = tmp_path / "models--org--repo" / "blobs"
    exact.mkdir(parents = True)
    other.mkdir(parents = True)
    if exact.parent.resolve() == other.parent.resolve():
        pytest.skip("case-insensitive filesystem; cannot collide cache dirs")
    (other / "stale.incomplete").write_bytes(b"x")

    assert xf.get_hf_download_state(["Org/Repo"]) == (0, False)


def test_single_folded_match_rejected_on_case_sensitive_fs(tmp_path, monkeypatch):
    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(tmp_path))
    lower = tmp_path / "models--org--repo" / "blobs"
    lower.mkdir(parents = True)
    if (tmp_path / "models--Org--Repo").exists():
        pytest.skip("case-insensitive filesystem; the folded dir is the same entry")
    (lower / "stale.incomplete").write_bytes(b"x")
    assert xf.get_hf_download_state(["Org/Repo"]) == (0, False)


def test_cache_dir_is_expanded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows home var
    blobs = tmp_path / "hfcache" / f"models--{REPO.replace('/', '--')}" / "blobs"
    blobs.mkdir(parents = True)
    (blobs / "p.incomplete").write_bytes(b"abc")

    total, has_incomplete = xf.get_hf_download_state([REPO], cache_dir = "~/hfcache")
    assert has_incomplete is True and total > 0


def test_status_callback_failure_does_not_kill_watchdog(hf_cache):
    blobs = _blobs_dir(hf_cache)
    (blobs / "x.incomplete").write_bytes(b"\0" * 1024)  # constant size -> stalls

    def boom(_message):
        raise RuntimeError("client disconnected")

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append, on_heartbeat = boom,
        interval = 0.05, stall_timeout = 0.3,
    )
    try:
        assert _wait(
            lambda: len(calls) >= 1, timeout = 3.0
        ), "a raising on_heartbeat killed stall detection"
    finally:
        stop.set()


DL_REPO, FILE = "ztest/xet-dl", "model-Q4_K_XL.gguf"


@pytest.fixture(autouse = True)
def _no_real_cache_hit(monkeypatch):
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: None)

    def _snap_miss(*a, **k):
        raise FileNotFoundError("not fully cached")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _snap_miss)
    monkeypatch.setattr(xf, "_default_prepare_for_http", lambda *a, **k: None)
    monkeypatch.delenv("UNSLOTH_DISABLE_XET", raising = False)
    monkeypatch.delenv("UNSLOTH_STABLE_DOWNLOADS", raising = False)
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising = False)
    monkeypatch.delenv("UNSLOTH_XET_ATTEMPTS", raising = False)
    monkeypatch.delenv("UNSLOTH_HTTP_ATTEMPTS", raising = False)
    # Set the backoff through the env knob, which also pins that 0 is honoured.
    monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", "0")


class _FakeAttempt:

    def __init__(self, results):
        self._results = list(results)
        self.calls = []
        self.owned_incomplete = None

    def __call__(
        self,
        repo_id,
        *,
        kind,
        params,
        token,
        repo_type,
        disable_xet,
        cancel_event,
        stall_timeout,
        interval,
        grace_period,
        on_status,
    ):
        self.calls.append(
            _types.SimpleNamespace(
                repo_id = repo_id,
                kind = kind,
                target = params.get("filename", repo_id),
                cache_dir = params.get("cache_dir"),
                subfolder = params.get("subfolder"),
                force_download = params.get("force_download"),
                restarts_partials = bool(params.get("_restart_partials")),
                disable_xet = disable_xet,
                repo_type = repo_type,
            )
        )
        result = self._results[len(self.calls) - 1]
        if self.owned_incomplete is not None and result[0] == "stall":
            # The real attempt publishes its child's open basenames only on a stall.
            params["_owned_incomplete_blobs"] = set(self.owned_incomplete)
        return result


def _install(monkeypatch, results, owned_incomplete = None):
    fake = _FakeAttempt(results)
    fake.owned_incomplete = owned_incomplete
    monkeypatch.setattr(xf, "_run_download_attempt", fake)
    return fake


def test_cached_file_short_circuits(monkeypatch, tmp_path):
    cached = tmp_path / "cached.gguf"
    cached.write_bytes(b"\0" * 8)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: str(cached))
    fake = _install(monkeypatch, [])

    out = xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert out == str(cached)
    assert fake.calls == [], "spawned a download for an already-cached file"


def test_cancel_before_start_raises_no_attempt(monkeypatch):
    fake = _install(monkeypatch, [])
    ev = threading.Event()
    ev.set()
    with pytest.raises(RuntimeError, match = "Cancelled"):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None, cancel_event = ev)
    assert fake.calls == []


def test_cancel_honored_even_when_file_cached(monkeypatch, tmp_path):
    cached = tmp_path / "cached.gguf"
    cached.write_bytes(b"\0" * 8)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: str(cached))
    fake = _install(monkeypatch, [])
    ev = threading.Event()
    ev.set()
    with pytest.raises(RuntimeError, match = "Cancelled"):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None, cancel_event = ev)
    assert fake.calls == []


def test_snapshot_cancel_honored_even_when_cached(monkeypatch, tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "model.safetensors").write_bytes(b"x")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    fake = _install(monkeypatch, [])
    ev = threading.Event()
    ev.set()
    with pytest.raises(RuntimeError, match = "Cancelled"):
        xf.snapshot_download_with_xet_fallback(DL_REPO, token = None, cancel_event = ev)
    assert fake.calls == []


def test_nonstall_error_propagates_without_fallback(monkeypatch):
    fake = _install(monkeypatch, [("error", "RepositoryNotFoundError: 404 not found")])
    expected_cls = xf._resolve_exception_class("RepositoryNotFoundError")
    assert expected_cls is not None and expected_cls is not RuntimeError
    with pytest.raises(expected_cls, match = "RepositoryNotFoundError"):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert len(fake.calls) == 1, "deterministic error must not trigger an HTTP fallback"
    assert fake.calls[0].disable_xet is False


def test_crashed_child_retries_over_http(monkeypatch):
    fake = _install(monkeypatch, [("crashed", "exited without a result"), ("ok", "/cache/x")])
    out = xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert out == "/cache/x"
    assert [c.disable_xet for c in fake.calls] == [False, True]


def test_crashed_child_on_every_rung_raises_transport_error(monkeypatch):
    fake = _install(
        monkeypatch, [("crashed", "boom"), ("crashed", "boom"), ("crashed", "boom")]
    )
    with pytest.raises(xf.DownloadTransportError, match = "boom"):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert [c.disable_xet for c in fake.calls] == [False, True, True]


def test_retryable_xet_error_retries_over_http(monkeypatch):
    fake = _install(monkeypatch, [("retryable_error", "CasClientError: request timed out"), ("ok", "/cache/x")])
    out = xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert out == "/cache/x"
    assert [c.disable_xet for c in fake.calls] == [False, True]


def test_retryable_error_on_every_rung_raises_transport_error(monkeypatch):
    err = ("retryable_error", "HfHubHTTPError: Server error '503 Service Unavailable' for url ...")
    fake = _install(monkeypatch, [err, err, err])
    with pytest.raises(xf.DownloadTransportError, match = "503"):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert [c.disable_xet for c in fake.calls] == [False, True, True]


def test_transport_error_is_a_stall_error_and_a_runtime_error(monkeypatch):
    assert issubclass(xf.DownloadTransportError, xf.DownloadStallError)
    err = ("retryable_error", "HfHubHTTPError: Server error '503 Service Unavailable' for url ...")
    _install(monkeypatch, [err, err, err])
    with pytest.raises(xf.DownloadStallError) as excinfo:
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert isinstance(excinfo.value, RuntimeError)
    assert "DownloadTransportError" in type(excinfo.value).__name__


def test_is_retryable_download_error_classification():
    def f(exc, on_xet = True):
        return xf._is_retryable_download_error(exc, on_xet = on_xet)

    assert f(Exception("hf_xet download failed: data processing error")) is True
    assert f(TimeoutError("connection reset by peer")) is True
    assert f(Exception("CasClientError: deadline exceeded")) is True

    class _Resp503(Exception):
        response = type("R", (), {"status_code": 503})()

    assert f(_Resp503("server error")) is True

    class _Status429(Exception):
        status_code = 429

    assert f(_Status429("Too Many Requests")) is True

    class _Status408(Exception):
        status_code = 408

    assert f(_Status408("Request Timeout")) is True

    class _Status416(Exception):
        status_code = 416

    assert f(_Status416("Range Not Satisfiable")) is False
    class RepositoryNotFoundError(Exception):
        pass

    assert f(RepositoryNotFoundError("404 Client Error")) is False

    class _Resp404(Exception):
        response = type("R", (), {"status_code": 404})()

    assert f(_Resp404("not found")) is False
    assert f(OSError(errno.ENOSPC, "No space left on device")) is False
    for on_xet in (True, False):
        assert f(_Status416("Range Not Satisfiable"), on_xet) is False, on_xet
        assert f(RepositoryNotFoundError("404 Client Error"), on_xet) is False, on_xet
        assert f(_Resp404("not found"), on_xet) is False, on_xet
        assert f(OSError(errno.ENOSPC, "No space left on device"), on_xet) is False, on_xet
        xet_full = RuntimeError(
            "Task error: File reconstruction error: IO Error: No space left on device (os error 28)"
        )
        assert f(xet_full, on_xet) is False, on_xet
        assert f(RuntimeError("Task error: IO Error: Disk quota exceeded (os error 122)"), on_xet) is False, on_xet
        assert f(RuntimeError("IO Error: Disc quota exceeded (os error 69)"), on_xet) is False, on_xet
        assert f(RuntimeError("IO Error: There is not enough space on the disk. (os error 112)"), on_xet) is False, on_xet
        assert f(PermissionError("cache dir is read-only"), on_xet) is False, on_xet

    # Unknown errors use the rung default: CAS RuntimeError read as deterministic skipped HTTP (1122).
    cas = RuntimeError(
        "Task error: File reconstruction error: CAS Client Error: Format error: "
        "I/O error: error decoding response body"
    )
    # Must reach the rung default, not a hint: the wording is xet-core's and may change.
    text = f"{type(cas).__name__}: {cas}".lower()
    assert not any(h in text for h in xf._TRANSIENT_ERROR_HINTS), "must not be hint-matched"
    assert f(cas, True) is True
    assert f(cas, False) is False
    assert f(ValueError("unexpected response payload"), True) is True
    assert f(ValueError("unexpected response payload"), False) is False


def test_local_entry_not_found_transient_is_retryable():
    def f(exc):
        return xf._is_retryable_download_error(exc, on_xet = True)

    class LocalEntryNotFoundError(Exception):
        pass

    transient = LocalEntryNotFoundError(
        "An error happened while trying to locate the file on the Hub and we cannot find the "
        "requested files in the local cache. Please check your connection and try again."
    )
    assert f(transient) is True
    timed_out = LocalEntryNotFoundError("Read timed out while fetching metadata")
    assert f(timed_out) is True
    offline = LocalEntryNotFoundError(
        "Cannot find the requested files in the disk cache and outgoing traffic has been disabled."
    )
    assert f(offline) is False
    assert "LocalEntryNotFoundError" in xf._DETERMINISTIC_ERROR_NAMES
    cls = xf._resolve_exception_class("LocalEntryNotFoundError")
    assert cls is not None and issubclass(cls, BaseException)


def test_immediate_success_uses_xet_only(monkeypatch):
    prepared = []
    monkeypatch.setattr(xf, "_default_prepare_for_http", lambda *a, **k: prepared.append(a))
    fake = _install(monkeypatch, [("ok", "/cache/model.gguf")])
    out = xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert out == "/cache/model.gguf"
    assert len(fake.calls) == 1 and fake.calls[0].disable_xet is False
    assert prepared == [], "no cache prep should run when Xet succeeds first try"


def test_stall_then_xet_retry_then_http_fallback_succeeds(monkeypatch):
    prepared = []
    monkeypatch.setattr(xf, "_default_prepare_for_http", lambda repo_type, repo_id, cache_dir = None, **k: prepared.append((repo_type, repo_id)))
    fake = _install(monkeypatch, [("stall", None), ("stall", None), ("ok", "/cache/model.gguf")])

    out = xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert out == "/cache/model.gguf"
    assert [c.disable_xet for c in fake.calls] == [False, False, True]
    assert prepared == [("model", DL_REPO)], "HTTP prep runs once, on the transport change only"


def test_recovered_xet_retry_never_reaches_http(monkeypatch):
    monkeypatch.setattr(
        xf, "_default_prepare_for_http", lambda *a, **k: pytest.fail("HTTP prep ran")
    )
    fake = _install(monkeypatch, [("stall", None), ("ok", "/cache/model.gguf")])
    out = xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert out == "/cache/model.gguf"
    assert [c.disable_xet for c in fake.calls] == [False, False]


def test_xet_retry_purges_the_dead_child_partial(monkeypatch):
    """hf_xet rebuilds from offset zero, so a dead child's partial would trip a false stall."""
    purged = []
    monkeypatch.setattr(
        xf, "_purge_owned_partials_for_xet_retry",
        lambda rt, rid, cache_dir = None, owned_incomplete_blobs = None: purged.append(rt),
    )
    monkeypatch.setattr(
        xf, "_default_prepare_for_http", lambda *a, **k: pytest.fail("HTTP prep ran on a Xet retry")
    )
    _install(monkeypatch, [("stall", None), ("ok", "/cache/model.gguf")])
    xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert purged == ["model"]


def test_injected_prepare_for_http_not_used_between_xet_attempts(monkeypatch):
    """Between Xet attempts the hook would stamp an "http" marker over a partial Xet owns."""
    monkeypatch.setattr(
        xf, "_default_prepare_for_http", lambda *a, **k: pytest.fail("generic prepare ran")
    )
    injected = []
    _install(monkeypatch, [("stall", None), ("stall", None), ("ok", "/cache/model.gguf")])
    out = xf.hf_hub_download_with_xet_fallback(
        DL_REPO, FILE, None, prepare_for_http_fn = lambda rt, rid: injected.append((rt, rid))
    )
    assert out == "/cache/model.gguf"
    assert injected == [("model", DL_REPO)], "exactly once, on the HTTP rung"


def test_pre_byte_stall_skips_the_xet_retry(monkeypatch):
    verdict = "Download did not start (xet transport) -- no data after 90s"
    fake = _install(monkeypatch, [("stall", verdict), ("ok", "/cache/model.gguf")])
    out = xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert out == "/cache/model.gguf"
    assert [c.disable_xet for c in fake.calls] == [False, True]


def test_attempts_knob_of_one_restores_the_old_ladder(monkeypatch):
    monkeypatch.setenv("UNSLOTH_XET_ATTEMPTS", "1")
    fake = _install(monkeypatch, [("stall", None), ("ok", "/cache/model.gguf")])
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None) == "/cache/model.gguf"
    assert [c.disable_xet for c in fake.calls] == [False, True]


def test_attempts_knob_extends_the_xet_budget(monkeypatch):
    monkeypatch.setenv("UNSLOTH_XET_ATTEMPTS", "3")
    fake = _install(
        monkeypatch, [("stall", None), ("stall", None), ("stall", None), ("ok", "/cache/x")]
    )
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None) == "/cache/x"
    assert [c.disable_xet for c in fake.calls] == [False, False, False, True]


def test_attempts_knob_rejects_junk_and_clamps(monkeypatch):
    for bad in ("", "abc", "0", "-3", "  "):
        monkeypatch.setenv("UNSLOTH_XET_ATTEMPTS", bad)
        assert xf.xet_attempts() == xf.DEFAULT_XET_ATTEMPTS, bad
    monkeypatch.setenv("UNSLOTH_XET_ATTEMPTS", "999")
    assert xf.xet_attempts() == xf._MAX_XET_ATTEMPTS
    monkeypatch.delenv("UNSLOTH_XET_ATTEMPTS")
    assert xf.xet_attempts() == xf.DEFAULT_XET_ATTEMPTS


def test_http_rung_retries_a_transient_error(monkeypatch):
    fake = _install(
        monkeypatch,
        [("retryable_error", "503 Service Unavailable"),
         ("retryable_error", "503 Service Unavailable"),
         ("ok", "/cache/x")],
    )
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None) == "/cache/x"
    assert [c.disable_xet for c in fake.calls] == [False, True, True]


def test_http_rung_retries_a_crash(monkeypatch):
    fake = _install(
        monkeypatch, [("crashed", "boom"), ("crashed", "boom"), ("ok", "/cache/x")]
    )
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None) == "/cache/x"
    assert [c.disable_xet for c in fake.calls] == [False, True, True]


def test_http_stall_still_raises_on_the_first_verdict(monkeypatch):
    fake = _install(monkeypatch, [("retryable_error", "503"), ("stall", None)])
    with pytest.raises(xf.DownloadStallError):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert [c.disable_xet for c in fake.calls] == [False, True]


SILENT = "Download did not start (https transport) -- no data after 90s"


def test_a_silent_hub_gets_a_second_http_process_only_without_a_xet_one(monkeypatch):
    """A download that began on Xet has had its second process by the time HTTP is silent too."""
    monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", "0")
    fake = _install(monkeypatch, [("stall", SILENT.replace("https", "xet")), ("stall", SILENT)])
    with pytest.raises(xf.DownloadStallError):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert [c.disable_xet for c in fake.calls] == [False, True]

    monkeypatch.setenv("UNSLOTH_DISABLE_XET", "1")
    fake = _install(monkeypatch, [("stall", SILENT), ("ok", "/cache/x")])
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None) == "/cache/x"
    assert [c.disable_xet for c in fake.calls] == [True, True]


@pytest.mark.parametrize("verdict, attempts", [
    ("Download appears stalled (https transport) -- no progress for 180s", "2"), (SILENT, "1"),
])
def test_a_frozen_http_transfer_and_a_budget_of_one_are_not_tried_again(monkeypatch, verdict, attempts):
    monkeypatch.setenv("UNSLOTH_DISABLE_XET", "1")
    monkeypatch.setenv("UNSLOTH_HTTP_ATTEMPTS", attempts)
    fake = _install(monkeypatch, [("stall", verdict)])
    with pytest.raises(xf.DownloadStallError):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert len(fake.calls) == 1


def test_http_attempts_knob_of_one_restores_the_single_http_rung(monkeypatch):
    monkeypatch.setenv("UNSLOTH_HTTP_ATTEMPTS", "1")
    fake = _install(
        monkeypatch, [("retryable_error", "503"), ("retryable_error", "503")]
    )
    with pytest.raises(xf.DownloadTransportError):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert [c.disable_xet for c in fake.calls] == [False, True]


def test_http_attempts_knob_extends_the_http_budget(monkeypatch):
    monkeypatch.setenv("UNSLOTH_HTTP_ATTEMPTS", "3")
    fake = _install(
        monkeypatch,
        [("retryable_error", "503"), ("retryable_error", "503"),
         ("retryable_error", "503"), ("ok", "/cache/x")],
    )
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None) == "/cache/x"
    assert [c.disable_xet for c in fake.calls] == [False, True, True, True]


def test_http_attempts_knob_rejects_junk_and_clamps(monkeypatch):
    for bad in ("", "abc", "0", "-3", "  "):
        monkeypatch.setenv("UNSLOTH_HTTP_ATTEMPTS", bad)
        assert xf.http_attempts() == xf.DEFAULT_HTTP_ATTEMPTS, bad
    monkeypatch.setenv("UNSLOTH_HTTP_ATTEMPTS", "999")
    assert xf.http_attempts() == xf._MAX_HTTP_ATTEMPTS
    monkeypatch.delenv("UNSLOTH_HTTP_ATTEMPTS")
    assert xf.http_attempts() == xf.DEFAULT_HTTP_ATTEMPTS


def test_http_retry_prepares_the_cache_exactly_once(monkeypatch):
    """Purging per child, sparing the fresh partial, would force a restart."""
    prepared = []
    monkeypatch.setattr(
        xf, "_default_prepare_for_http",
        lambda repo_type, repo_id, cache_dir = None, **k: prepared.append((repo_type, repo_id)),
    )
    monkeypatch.setattr(xf, "has_active_incomplete_blobs", lambda *a, **k: False)
    fake = _install(
        monkeypatch,
        [("retryable_error", "503"), ("retryable_error", "503"), ("ok", "/cache/x")],
    )
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None) == "/cache/x"
    assert prepared == [("model", DL_REPO)], "exactly once, at the transport change"
    assert [c.force_download for c in fake.calls] == [False, False, False]


def test_cancel_in_the_http_failure_window_reports_cancelled(monkeypatch):
    cancel = threading.Event()
    fake = _install(
        monkeypatch, [("retryable_error", "503"), ("retryable_error", "503"), ("ok", "/cache/x")]
    )
    original = fake.__call__

    def _cancel_after_second(*args, **kwargs):
        result = original(*args, **kwargs)
        if len(fake.calls) == 2:
            cancel.set()
        return result

    monkeypatch.setattr(xf, "_run_download_attempt", _cancel_after_second)
    with pytest.raises(RuntimeError, match = "Cancelled"):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None, cancel_event = cancel)
    assert [c.disable_xet for c in fake.calls] == [False, True]


def test_wait_before_http_retry_is_interruptible(monkeypatch):
    monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", "30")
    cancel = threading.Event()
    cancel.set()
    started = time.monotonic()
    with pytest.raises(RuntimeError, match = "Cancelled"):
        xf._wait_before_http_retry(cancel)
    assert time.monotonic() - started < 5.0, "must not sit out the whole backoff"
    monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", "0.01")
    xf._wait_before_http_retry(None)


def test_transient_xet_error_is_charged_only_when_http_rescues_it(monkeypatch):
    outcomes = []
    monkeypatch.setattr(xf, "_record_xet_outcome", lambda ok, reason = "": outcomes.append(ok))
    err = ("retryable_error", "503 Service Unavailable")
    _install(monkeypatch, [err, err, err])
    with pytest.raises(xf.DownloadTransportError):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert outcomes == [], "both rungs failed the same way: not a Xet verdict"

    outcomes.clear()
    _install(monkeypatch, [err, ("ok", "/cache/x")])
    xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert outcomes == [False], "HTTP finished what Xet could not: charge it"


def test_crash_on_xet_is_charged_only_when_http_rescues_it(monkeypatch):
    outcomes = []
    monkeypatch.setattr(xf, "_record_xet_outcome", lambda ok, reason = "": outcomes.append(ok))
    _install(monkeypatch, [("crashed", "boom"), ("crashed", "boom"), ("crashed", "boom")])
    with pytest.raises(xf.DownloadTransportError):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert outcomes == []

    outcomes.clear()
    _install(monkeypatch, [("crashed", "boom"), ("ok", "/cache/x")])
    xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert outcomes == [False]


def test_offline_mode_is_deterministic_on_both_rungs(monkeypatch):
    """OfflineModeIsEnabled needs a _DETERMINISTIC_ERROR_NAMES entry or purges offline repos."""
    from huggingface_hub.errors import OfflineModeIsEnabled

    assert "OfflineModeIsEnabled" in xf._DETERMINISTIC_ERROR_NAMES
    exc = OfflineModeIsEnabled(
        "Offline mode is enabled. To disable it, please unset the HF_HUB_OFFLINE environment variable."
    )
    assert isinstance(exc, OSError) and getattr(exc, "errno", None) is None
    for on_xet in (True, False):
        assert xf._is_retryable_download_error(exc, on_xet = on_xet) is False, on_xet


def test_deterministic_http_error_does_not_charge_a_held_transport_fault(monkeypatch):
    outcomes = []
    monkeypatch.setattr(xf, "_record_xet_outcome", lambda ok, reason = "": outcomes.append(ok))
    _install(
        monkeypatch,
        [("retryable_error", "503 Service Unavailable"),
         ("error", "OSError: [Errno 28] No space left on device")],
    )
    with pytest.raises(OSError, match = "No space left"):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert outcomes == [], "neither rung finished: not a Xet verdict"


def test_a_stall_is_still_charged_when_a_later_error_ends_the_ladder(monkeypatch):
    outcomes = []
    monkeypatch.setattr(xf, "_record_xet_outcome", lambda ok, reason = "": outcomes.append(ok))
    _install(
        monkeypatch,
        [("stall", None), ("error", "RepositoryNotFoundError: gone")],
    )
    with pytest.raises(Exception):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert outcomes == [False]


def test_http_retry_resumes_instead_of_forcing_a_second_clean_redownload(monkeypatch):
    monkeypatch.setattr(xf, "_default_prepare_for_http", lambda *a, **k: None)
    monkeypatch.setattr(xf, "has_active_incomplete_blobs", lambda *a, **k: True)
    # The partial is present at the transition and gone after the forced child, so resume is safe.
    seen = {"n": 0}

    def _unsafe(*a, **k):
        seen["n"] += 1
        return set()

    monkeypatch.setattr(xf, "_incomplete_partial_names", _unsafe)
    fake = _install(
        monkeypatch,
        [("retryable_error", "503"), ("retryable_error", "503"), ("ok", "/cache/x")],
    )
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None) == "/cache/x"
    assert [c.force_download for c in fake.calls] == [False, True, False], (
        "Xet as asked, one clean HTTP re-download, then resumable retries"
    )


def test_http_retry_keeps_forcing_while_the_unsafe_partial_survives(monkeypatch):
    """hub unlinks .incomplete after HEAD, so resuming with the unsafe partial present corrupts."""
    monkeypatch.setattr(xf, "_default_prepare_for_http", lambda *a, **k: None)
    monkeypatch.setattr(xf, "has_active_incomplete_blobs", lambda *a, **k: True)
    monkeypatch.setattr(
        xf, "_incomplete_partial_names", lambda *a, **k: {"blob.incomplete"}
    )
    fake = _install(
        monkeypatch,
        [("retryable_error", "503"), ("crashed", "died in HEAD"), ("ok", "/cache/x")],
    )
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None) == "/cache/x"
    assert [c.force_download for c in fake.calls] == [False, True, True], (
        "the partial is still there, so the retry must re-download cleanly rather than resume it"
    )


def test_http_retry_keeps_a_caller_requested_force_download(monkeypatch):
    monkeypatch.setattr(xf, "_default_prepare_for_http", lambda *a, **k: None)
    monkeypatch.setattr(xf, "has_active_incomplete_blobs", lambda *a, **k: True)
    fake = _install(
        monkeypatch,
        [("retryable_error", "503"), ("retryable_error", "503"), ("ok", "/cache/x")],
    )
    assert xf.hf_hub_download_with_xet_fallback(
        DL_REPO, FILE, None, force_download = True) == "/cache/x"
    assert [c.force_download for c in fake.calls] == [True, True, True]


def test_http_retry_backoff_honours_zero(monkeypatch):
    monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", "0")
    assert xf._http_retry_backoff() == 0.0
    monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", "1.5")
    assert xf._http_retry_backoff() == 1.5
    for bad in ("abc", "-1", "  "):
        monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", bad)
        assert xf._http_retry_backoff() == xf.DEFAULT_HTTP_RETRY_BACKOFF, bad
    monkeypatch.delenv("UNSLOTH_HTTP_RETRY_BACKOFF")
    assert xf._http_retry_backoff() == xf.DEFAULT_HTTP_RETRY_BACKOFF
    monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", "0")
    started = time.monotonic()
    xf._wait_before_http_retry(None)
    assert time.monotonic() - started < 1.0


def test_recovered_stall_is_not_charged_to_the_machine(monkeypatch):
    """Two recorded stalls would let one download hit the two-consecutive-failure demotion."""
    outcomes = []
    monkeypatch.setattr(xf, "_record_xet_outcome", lambda ok, reason = "": outcomes.append(ok))
    _install(monkeypatch, [("stall", None), ("ok", "/cache/x")])
    xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert outcomes == [True], "a stall the retry recovered from is noise, not evidence"


def test_exhausted_xet_records_exactly_one_failure(monkeypatch):
    outcomes = []
    monkeypatch.setattr(xf, "_record_xet_outcome", lambda ok, reason = "": outcomes.append(ok))
    _install(monkeypatch, [("stall", None), ("stall", None), ("ok", "/cache/x")])
    xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert outcomes == [False]


def test_deferred_stall_is_reported_when_a_later_attempt_errors(monkeypatch):
    outcomes = []
    monkeypatch.setattr(xf, "_record_xet_outcome", lambda ok, reason = "": outcomes.append(ok))
    _install(
        monkeypatch,
        [("stall", None), ("error", "RepositoryNotFoundError: gone")],
    )
    with pytest.raises(Exception):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert outcomes == [False]


def test_cancel_between_xet_attempts_spawns_nothing(monkeypatch):
    outcomes = []
    monkeypatch.setattr(xf, "_record_xet_outcome", lambda ok, reason = "": outcomes.append(ok))
    cancel = threading.Event()
    fake = _install(monkeypatch, [("stall", None), ("ok", "/cache/x")])

    original = fake.__call__

    def _cancel_after_first(*args, **kwargs):
        result = original(*args, **kwargs)
        cancel.set()
        return result

    monkeypatch.setattr(xf, "_run_download_attempt", _cancel_after_first)
    with pytest.raises(RuntimeError, match = "Cancelled"):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None, cancel_event = cancel)
    assert [c.disable_xet for c in fake.calls] == [False]
    assert outcomes == []


def test_stall_on_every_rung_raises_download_stall_error(monkeypatch):
    fake = _install(monkeypatch, [("stall", None), ("stall", None), ("stall", None)])
    with pytest.raises(xf.DownloadStallError):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert [c.disable_xet for c in fake.calls] == [False, False, True]


def test_cancelled_midattempt_raises_no_fallback(monkeypatch):
    fake = _install(monkeypatch, [("cancelled", None)])
    with pytest.raises(RuntimeError, match = "Cancelled"):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert len(fake.calls) == 1


def test_per_file_independent_fallback(monkeypatch):
    fake = _install(
        monkeypatch, [("ok", "/a"), ("stall", None), ("stall", None), ("ok", "/b")]
    )
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, "shardA.gguf", None) == "/a"
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, "shardB.gguf", None) == "/b"
    assert [c.disable_xet for c in fake.calls] == [False, False, False, True]


def test_unsloth_disable_xet_forces_http_first(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DISABLE_XET", "1")
    fake = _install(monkeypatch, [("ok", "/http/model.gguf")])
    out = xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert out == "/http/model.gguf"
    assert len(fake.calls) == 1 and fake.calls[0].disable_xet is True


def test_unsloth_disable_xet_stall_raises_no_retry(monkeypatch):
    monkeypatch.setenv("UNSLOTH_DISABLE_XET", "1")
    fake = _install(monkeypatch, [("stall", None)])
    with pytest.raises(xf.DownloadStallError):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert len(fake.calls) == 1


def test_file_path_accepts_cache_dir(monkeypatch):
    fake = _install(monkeypatch, [("ok", "/cache/model.gguf")])
    out = xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None, cache_dir = "/custom/cache")
    assert out == "/cache/model.gguf"
    assert fake.calls[0].cache_dir == "/custom/cache"


class _FakeProc:
    def __init__(self, recorder):
        self._rec = recorder
        self.pid = 4242
        self.exitcode = 0

    def start(self):
        self._rec["disable_xet"] = os.environ.get("HF_HUB_DISABLE_XET")
        self._rec["hf_transfer"] = os.environ.get("HF_HUB_ENABLE_HF_TRANSFER")
        self._rec["skip_gpu_init"] = os.environ.get("UNSLOTH_ZOO_DISABLE_GPU_INIT")
        self._rec["main_file"] = getattr(sys.modules.get("__main__"), "__file__", None)
        # hf_xet reads HF_XET_* at import, so only the spawn window can set them.
        self._rec["xet"] = {k: v for k, v in os.environ.items() if k.startswith("HF_XET_")}

    def is_alive(self):
        return False

    def join(self, timeout = None):
        pass


class _FakeQueue:
    def __init__(self, result):
        self._result = result

    def get(self, timeout = None):
        return self._result

    def get_nowait(self):
        return self._result

    def put(self, item):
        pass


class _FakeCtx:
    def __init__(self, recorder, result):
        self._rec = recorder
        self._result = result

    def Process(self, *, target = None, kwargs = None, daemon = None):
        return _FakeProc(self._rec)

    def Queue(self):
        return _FakeQueue(self._result)


def test_http_retry_sets_disable_xet_before_spawn(monkeypatch):
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising = False)
    monkeypatch.delenv("HF_HUB_ENABLE_HF_TRANSFER", raising = False)
    rec: dict = {}
    monkeypatch.setattr(xf, "_CTX", _FakeCtx(rec, {"ok": True, "path": "/cache/x"}))

    kind_result, payload = xf._run_download_attempt(
        DL_REPO, kind = "snapshot", params = {"repo_id": DL_REPO}, token = None,
        repo_type = "model", disable_xet = True, cancel_event = None,
        stall_timeout = 0.2, interval = 0.05, grace_period = 0.2, on_status = None,
    )
    assert (kind_result, payload) == ("ok", "/cache/x")
    assert rec["disable_xet"] == "1"
    assert rec["hf_transfer"] == "0"
    assert "HF_HUB_DISABLE_XET" not in os.environ


def test_xet_attempt_does_not_force_disable_before_spawn(monkeypatch):
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising = False)
    rec: dict = {}
    monkeypatch.setattr(xf, "_CTX", _FakeCtx(rec, {"ok": True, "path": "/cache/x"}))
    xf._run_download_attempt(
        DL_REPO, kind = "snapshot", params = {"repo_id": DL_REPO}, token = None,
        repo_type = "model", disable_xet = False, cancel_event = None,
        stall_timeout = 0.2, interval = 0.05, grace_period = 0.2, on_status = None,
    )
    assert rec["disable_xet"] is None


def _spawn_xet_env(monkeypatch) -> dict:
    rec: dict = {}
    monkeypatch.setattr(xf, "_CTX", _FakeCtx(rec, {"ok": True, "path": "/cache/x"}))
    xf._run_download_attempt(
        DL_REPO, kind = "snapshot", params = {"repo_id": DL_REPO}, token = None,
        repo_type = "model", disable_xet = False, cancel_event = None,
        stall_timeout = 0.2, interval = 0.05, grace_period = 0.2, on_status = None,
    )
    return rec["xet"]


def test_child_keeps_a_user_set_high_performance_flag(monkeypatch):
    from unsloth_zoo.hf_xet_tuning import _CAPS_VOIDED_BY_HIGH_PERFORMANCE

    for var in ("HF_XET_HP", "UNSLOTH_XET_FORCE_CAPS", "UNSLOTH_XET_ALLOW_HIGH_PERFORMANCE"):
        monkeypatch.delenv(var, raising = False)
    for key in _CAPS_VOIDED_BY_HIGH_PERFORMANCE:
        monkeypatch.delenv(key, raising = False)
    monkeypatch.setenv("HF_XET_HIGH_PERFORMANCE", "1")

    child = _spawn_xet_env(monkeypatch)
    assert child["HF_XET_HIGH_PERFORMANCE"] == "1"
    for key in _CAPS_VOIDED_BY_HIGH_PERFORMANCE:
        assert key not in child, key
    assert child["HF_XET_CLIENT_RETRY_MAX_ATTEMPTS"] == "2"


def test_child_is_capped_when_nothing_asked_otherwise(monkeypatch):
    for var in ("HF_XET_HIGH_PERFORMANCE", "HF_XET_HP", "UNSLOTH_XET_FORCE_CAPS"):
        monkeypatch.delenv(var, raising = False)
    monkeypatch.delenv("HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT", raising = False)

    child = _spawn_xet_env(monkeypatch)
    assert child["HF_XET_HIGH_PERFORMANCE"] == "0"
    assert child["HF_XET_HP"] == "0"
    assert int(child["HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT"]) > 0


def test_force_caps_still_beats_the_flag_for_the_child(monkeypatch):
    monkeypatch.delenv("HF_XET_HP", raising = False)
    monkeypatch.setenv("HF_XET_HIGH_PERFORMANCE", "1")
    monkeypatch.setenv("UNSLOTH_XET_FORCE_CAPS", "1")

    child = _spawn_xet_env(monkeypatch)
    assert child["HF_XET_HIGH_PERFORMANCE"] == "0"
    assert int(child["HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT"]) > 0


def test_the_child_is_sized_for_the_cache_dir_it_was_given(monkeypatch, tmp_path):
    """hub writes to cache_dir when given, so disk space must be judged on that volume."""
    import collections
    import shutil

    from unsloth_zoo import hf_xet_tuning as tuning

    GB = 1_000_000_000
    roomy = tmp_path / "roomy"
    tight = tmp_path / "tight"
    for directory in (roomy, tight):
        directory.mkdir()
    usage = collections.namedtuple("usage", "total used free")

    def _disk_usage(path):
        text = str(path)
        if text.startswith(str(tight)):
            return usage(1 * GB, 1 * GB, 0)
        if text.startswith(str(roomy)):
            return usage(9000 * GB, 1000 * GB, 8000 * GB)
        raise OSError(f"unexpected filesystem: {text}")

    monkeypatch.setattr(shutil, "disk_usage", _disk_usage)
    monkeypatch.setattr(tuning, "_psutil_memory", lambda: (2048 * GB, 2048 * GB))
    monkeypatch.setattr(tuning, "cgroup_memory_limit", lambda: None)
    for var in ("HF_XET_HIGH_PERFORMANCE", "HF_XET_HP", "UNSLOTH_XET_FORCE_CAPS"):
        monkeypatch.delenv(var, raising = False)
    monkeypatch.delenv("HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT", raising = False)

    def _child(cache_dir, hub_cache) -> dict:
        monkeypatch.setenv("HF_HUB_CACHE", str(hub_cache))
        rec: dict = {}
        monkeypatch.setattr(xf, "_CTX", _FakeCtx(rec, {"ok": True, "path": "/cache/x"}))
        xf._run_download_attempt(
            DL_REPO, kind = "snapshot",
            params = {"repo_id": DL_REPO, "cache_dir": str(cache_dir)}, token = None,
            repo_type = "model", disable_xet = False, cancel_event = None,
            stall_timeout = 0.2, interval = 0.05, grace_period = 0.2, on_status = None,
        )
        return rec["xet"]

    child = _child(tight / "hub", roomy / "hub")
    assert int(child["HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT"]) == 1 * GB
    child = _child(roomy / "hub", tight / "hub")
    assert int(child["HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT"]) == 64 * GB


class _EmptyQueue:
    def get(self, timeout = None):
        import queue as _queue
        raise _queue.Empty

    def get_nowait(self):
        import queue as _queue
        raise _queue.Empty

    def put(self, item):
        pass


def test_run_attempt_no_result_is_crashed(monkeypatch):
    rec: dict = {}

    class _Ctx:
        def Process(self, *, target = None, kwargs = None, daemon = None):
            return _FakeProc(rec)

        def Queue(self):
            return _EmptyQueue()

    monkeypatch.setattr(xf, "_CTX", _Ctx())
    kind_result, _ = xf._run_download_attempt(
        DL_REPO, kind = "snapshot", params = {"repo_id": DL_REPO}, token = None,
        repo_type = "model", disable_xet = False, cancel_event = None,
        stall_timeout = 0.2, interval = 0.05, grace_period = 0.2, on_status = None,
    )
    assert kind_result == "crashed"


def test_parent_never_carries_the_skip_gpu_init_flag(monkeypatch):
    """Studio imports unsloth_zoo in one thread while another starts a download: the flag would stub triton for good."""
    monkeypatch.delenv("UNSLOTH_ZOO_DISABLE_GPU_INIT", raising = False)
    rec: dict = {}
    monkeypatch.setattr(xf, "_CTX", _FakeCtx(rec, {"ok": True, "path": "/cache/x"}))

    xf._run_download_attempt(
        DL_REPO, kind = "snapshot", params = {"repo_id": DL_REPO}, token = None,
        repo_type = "model", disable_xet = False, cancel_event = None,
        stall_timeout = 0.2, interval = 0.05, grace_period = 0.2, on_status = None,
    )
    assert rec["skip_gpu_init"] is None
    assert "UNSLOTH_ZOO_DISABLE_GPU_INIT" not in os.environ


def test_a_real_spawned_child_sets_the_skip_gpu_init_flag_for_itself(tmp_path):
    """Spawn imports the entry's module and a main file first; neither may reach unsloth_zoo without the flag."""
    flag = "UNSLOTH_ZOO_DISABLE_GPU_INIT"
    hub, zoo = tmp_path / "huggingface_hub", tmp_path / "unsloth_zoo"
    hub.mkdir()
    zoo.mkdir()
    (hub / "__init__.py").write_text("""
import os, sys
def hf_hub_download(*args, **kwargs):
    early = "unsloth_zoo" in sys.modules
    import unsloth_zoo
    return f"{early} {unsloth_zoo.FLAG} {os.getpid()}"
""", encoding = "utf-8")
    (hub / "constants.py").write_text("HF_HUB_CACHE = ''\n", encoding = "utf-8")
    (zoo / "__init__.py").write_text(f"import os\nFLAG = os.environ.get({flag!r})\n", encoding = "utf-8")
    program = tmp_path / "program.py"
    program.write_text("""
import os, sys
import unsloth_zoo
from unsloth_zoo_downloads import hf_xet_fallback as xf
kind, answer = xf._run_download_attempt(
    "org/none", kind = "file", params = {"repo_id": "org/none", "filename": "a", "cache_dir": sys.argv[1]},
    token = None, repo_type = "model", disable_xet = True, cancel_event = None,
    stall_timeout = 60, interval = 0.05, grace_period = 1, on_status = None,
)
print(kind, answer, os.getpid(), unsloth_zoo.FLAG)
""", encoding = "utf-8")
    env = {k: v for k, v in os.environ.items() if k != flag}
    root = str(Path(xf.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(tmp_path), root, env.get("PYTHONPATH"))))
    out = subprocess.run(
        [sys.executable, str(program), str(tmp_path / "cache")], env = env, capture_output = True, text = True, timeout = 120,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    kind, early, child_flag, child_pid, parent_pid, parent_flag = out.stdout.split()
    assert (kind, early, child_flag, parent_flag) == ("ok", "False", "1", "None"), out.stdout
    assert child_pid != parent_pid


def test_spawn_repoints_main_file_and_restores(monkeypatch):
    main_mod = sys.modules["__main__"]
    monkeypatch.setattr(main_mod, "__file__", "/fake/user_script.py", raising = False)
    rec: dict = {}
    monkeypatch.setattr(xf, "_CTX", _FakeCtx(rec, {"ok": True, "path": "/cache/x"}))

    xf._run_download_attempt(
        DL_REPO, kind = "snapshot", params = {"repo_id": DL_REPO}, token = None,
        repo_type = "model", disable_xet = False, cancel_event = None,
        stall_timeout = 0.2, interval = 0.05, grace_period = 0.2, on_status = None,
    )
    assert rec["main_file"] == xf.__file__
    assert main_mod.__file__ == "/fake/user_script.py"


def test_scrub_secrets_handles_boolean_token():
    out = xf._default_scrub_secrets("auth failed for hf_abcdefghij", hf_token = True)
    assert "hf_abcdefghij" not in out and "***" in out


def test_scrub_redacts_presigned_url():
    url = (
        "https://cas-bridge.xethub.hf.co/xet-bridge-us/abc/def"
        "?X-Amz-Signature=deadbeefcafe&X-Amz-Credential=AKIAEXAMPLE123"
    )
    out = xf._default_scrub_secrets(f"403 Client Error for url: {url}")
    assert "X-Amz-Signature" not in out
    assert "deadbeefcafe" not in out and "AKIAEXAMPLE123" not in out
    assert "cas-bridge.xethub.hf.co/xet-bridge-us/abc/def?***" in out
    plain = xf._default_scrub_secrets("see https://huggingface.co/org/repo?download=true now")
    assert "download=true" in plain


def test_scrub_redaction_preserves_surrounding_delimiters():
    embedded = (
        '{"error": "403", "url": '
        '"https://cas-bridge.xethub.hf.co/x/y?X-Amz-Signature=deadbeef&X-Amz-Expires=3600"}'
    )
    out = xf._default_scrub_secrets(embedded)
    assert "deadbeef" not in out
    assert "cas-bridge.xethub.hf.co/x/y?***" in out
    assert out.endswith('"}')
    wrapped = "(https://s3.amazonaws.com/b/k?X-Amz-Signature=abc123) tail"
    out2 = xf._default_scrub_secrets(wrapped)
    assert "abc123" not in out2 and "?***)" in out2 and out2.endswith(") tail")


def test_local_files_only_file_resolves_in_process(monkeypatch):
    seen = {}

    def _dl(*a, **k):
        seen.update(k)
        return "/cache/file.gguf"

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", _dl)
    fake = _install(monkeypatch, [])
    out = xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None, local_files_only = True)
    assert out == "/cache/file.gguf"
    assert seen.get("local_files_only") is True
    assert fake.calls == [], "local_files_only must not spawn a download child"


def test_local_files_only_snapshot_resolves_in_process(monkeypatch):
    seen = {}

    def _snap(*a, **k):
        seen.update(k)
        return "/cache/snap"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _snap)
    fake = _install(monkeypatch, [])
    out = xf.snapshot_download_with_xet_fallback(DL_REPO, token = None, local_files_only = True)
    assert out == "/cache/snap"
    assert seen.get("local_files_only") is True
    assert fake.calls == [], "local_files_only must not spawn a download child"


def test_file_probe_uses_expanded_cache_dir(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # Windows home var
    seen = {}

    def _probe(repo_id, filename, *, repo_type, revision, cache_dir):
        seen["cache_dir"] = cache_dir
        return None

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", _probe)
    fake = _install(monkeypatch, [("ok", "/cache/x")])
    xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None, cache_dir = "~/hfcache")
    assert seen["cache_dir"] == str(tmp_path / "hfcache")
    assert fake.calls[0].cache_dir == str(tmp_path / "hfcache")


def test_pathlib_cache_dir_is_expanded(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    fake = _install(monkeypatch, [("ok", "/cache/snap")])
    xf.snapshot_download_with_xet_fallback(
        DL_REPO, token = None, cache_dir = Path("~/hfcache")
    )
    assert fake.calls[0].cache_dir == str(tmp_path / "hfcache")


def test_subfolder_forwarded_to_file_download(monkeypatch):
    probed = {}

    def _probe(repo_id, filename, *, repo_type, revision, cache_dir):
        probed["filename"] = filename
        return None

    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", _probe)
    fake = _install(monkeypatch, [("ok", "/cache/x")])
    out = xf.hf_hub_download_with_xet_fallback(
        DL_REPO, FILE, None, subfolder = "checkpoint-10"
    )
    assert out == "/cache/x"
    assert probed["filename"] == f"checkpoint-10/{FILE}"
    assert fake.calls[0].subfolder == "checkpoint-10"


def test_file_download_defaults_token_to_none(monkeypatch):
    fake = _install(monkeypatch, [("ok", "/cache/x")])
    out = xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE)
    assert out == "/cache/x" and len(fake.calls) == 1


def test_unrelated_partial_does_not_block_clean_cached_snapshot(hf_cache, monkeypatch):
    blobs = _blobs_dir(hf_cache, DL_REPO)
    repo_dir = blobs.parent
    snap = repo_dir / "snapshots" / "goodsha"
    snap.mkdir(parents = True)
    good = blobs / "good"
    good.write_bytes(b"weights")
    (snap / "model.safetensors").symlink_to(good)
    (blobs / "other.incomplete").write_bytes(b"abc")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    fake = _install(monkeypatch, [])
    out = xf.snapshot_download_with_xet_fallback(DL_REPO, token = None)
    assert out == str(snap), "clean cached snapshot rejected by an unrelated partial"
    assert fake.calls == [], "spawned a download despite a clean requested snapshot"


def test_retry_status_failure_does_not_abort_fallback(monkeypatch):
    fake = _install(monkeypatch, [("stall", None), ("stall", None), ("ok", "/cache/x")])

    def boom(_message):
        raise RuntimeError("client gone")

    out = xf.snapshot_download_with_xet_fallback(DL_REPO, token = None, on_status = boom)
    assert out == "/cache/x"
    assert [c.disable_xet for c in fake.calls] == [False, False, True]


def test_unclearable_partial_restarts_only_its_file(hf_cache, monkeypatch):
    # The autouse fixture no-ops _default_prepare_for_http, so the partial stays.
    (_blobs_dir(hf_cache, DL_REPO) / "x.incomplete").write_bytes(b"abc")
    fake = _install(monkeypatch, [("stall", None), ("stall", None), ("ok", "/cache/x")])
    out = xf.snapshot_download_with_xet_fallback(DL_REPO, token = None)
    assert out == "/cache/x"
    # Xet rewrites from zero, and a repo-wide force discards finalized blobs, so none is forced.
    assert [c.restarts_partials for c in fake.calls] == [False, False, True]
    assert [c.force_download for c in fake.calls] == [False, False, False]


def test_snapshot_fast_path_no_child(hf_cache, monkeypatch):
    blobs = _blobs_dir(hf_cache, DL_REPO)
    snap = blobs.parent / "snapshots" / "sha"
    snap.mkdir(parents = True)
    weight = blobs / "w"
    weight.write_bytes(b"\0" * 16)
    (snap / "model.safetensors").symlink_to(weight)
    (snap / "config.json").write_text("{}")
    seen = {}

    def _snap(*a, **k):
        seen["local_files_only"] = k.get("local_files_only")
        return str(snap)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _snap)
    fake = _install(monkeypatch, [])
    out = xf.snapshot_download_with_xet_fallback(DL_REPO, token = None)
    assert out == str(snap)
    assert seen["local_files_only"] is True
    assert fake.calls == [], "spawned a download for an already-cached snapshot"


def test_snapshot_dir_is_complete_unit(tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text("{}")
    assert hcs.snapshot_dir_is_complete(snap) is False
    blob = tmp_path / "blob"
    blob.write_bytes(b"weights")
    (snap / "model.safetensors").symlink_to(blob)
    assert hcs.snapshot_dir_is_complete(snap) is True


def test_snapshot_dir_is_complete_broken_symlink(tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "model.safetensors").symlink_to(tmp_path / "missing")
    assert hcs.snapshot_dir_is_complete(snap) is False


def test_snapshot_dir_is_complete_missing_shard(tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    blob = tmp_path / "blob"
    blob.write_bytes(b"x")
    (snap / "model-00001-of-00002.safetensors").symlink_to(blob)
    (snap / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00002.safetensors",
                    "b": "model-00002-of-00002.safetensors",
                }
            }
        )
    )
    assert hcs.snapshot_dir_is_complete(snap) is False
    (snap / "model-00002-of-00002.safetensors").symlink_to(blob)
    assert hcs.snapshot_dir_is_complete(snap) is True


def test_snapshot_dir_is_complete_missing_shard_without_index(tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    blob = tmp_path / "blob"
    blob.write_bytes(b"x")
    (snap / "model-00001-of-00003.safetensors").symlink_to(blob)
    assert hcs.snapshot_dir_is_complete(snap) is False
    (snap / "model-00002-of-00003.safetensors").symlink_to(blob)
    assert hcs.snapshot_dir_is_complete(snap) is False
    (snap / "model-00003-of-00003.safetensors").symlink_to(blob)
    assert hcs.snapshot_dir_is_complete(snap) is False
    (snap / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "a": "model-00001-of-00003.safetensors",
                    "b": "model-00002-of-00003.safetensors",
                    "c": "model-00003-of-00003.safetensors",
                }
            }
        )
    )
    assert hcs.snapshot_dir_is_complete(snap) is True


def test_snapshot_dir_is_complete_ignores_trainer_artifacts(tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    blob = tmp_path / "blob"
    blob.write_bytes(b"x")
    for junk in (
        "training_args.bin", "optimizer.pt", "scheduler.pt",
        "rng_state.pth", "rng_state_0.pth", "scaler.pt",
    ):
        (snap / junk).symlink_to(blob)
    (snap / "config.json").write_text("{}")
    assert hcs.snapshot_dir_is_complete(snap) is False
    (snap / "model.safetensors").symlink_to(blob)
    assert hcs.snapshot_dir_is_complete(snap) is True


def test_snapshot_dir_is_complete_checkpoint_index_does_not_gate_root(tmp_path):
    snap = tmp_path / "snap"
    (snap / "checkpoint-7").mkdir(parents = True)
    blob = tmp_path / "blob"
    blob.write_bytes(b"x")
    (snap / "model.safetensors").symlink_to(blob)
    (snap / "checkpoint-7" / "model-00001-of-00002.safetensors").symlink_to(blob)
    (snap / "checkpoint-7" / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors",
                                   "b": "model-00002-of-00002.safetensors"}})
    )
    assert hcs.snapshot_dir_is_complete(snap) is True


def test_fast_path_rejects_config_only_snapshot(hf_cache, monkeypatch):
    blobs = _blobs_dir(hf_cache, DL_REPO)
    snap = blobs.parent / "snapshots" / "sha"
    snap.mkdir(parents = True)
    cfg_blob = blobs / "cfg"
    cfg_blob.write_text("{}")
    (snap / "config.json").symlink_to(cfg_blob)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    fake = _install(monkeypatch, [("ok", "/cache/snap-fresh")])
    out = xf.snapshot_download_with_xet_fallback(DL_REPO, token = None)
    assert out == "/cache/snap-fresh" and len(fake.calls) == 1


def test_fast_path_requires_each_named_weight(hf_cache, monkeypatch):
    blobs = _blobs_dir(hf_cache, DL_REPO)
    snap = blobs.parent / "snapshots" / "sha"
    snap.mkdir(parents = True)
    base_blob = blobs / "w"
    base_blob.write_bytes(b"x")
    (snap / "model.safetensors").symlink_to(base_blob)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: str(snap))
    fake = _install(monkeypatch, [("ok", "/cache/snap-fresh")])
    out = xf.snapshot_download_with_xet_fallback(
        DL_REPO, token = None,
        allow_patterns = ["model.safetensors", "adapter_model.safetensors"],
    )
    assert out == "/cache/snap-fresh" and len(fake.calls) == 1


def test_child_broken_snapshot_retries_over_http(monkeypatch, tmp_path):
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "model.safetensors").symlink_to(tmp_path / "missing")
    clean = tmp_path / "clean"
    clean.mkdir()
    blob = tmp_path / "b"
    blob.write_bytes(b"x")
    (clean / "model.safetensors").symlink_to(blob)
    fake = _install(monkeypatch, [("ok", str(broken)), ("ok", str(clean))])
    out = xf.snapshot_download_with_xet_fallback(DL_REPO, token = None)
    assert out == str(clean)
    assert [c.disable_xet for c in fake.calls] == [False, True]


def test_child_broken_snapshot_after_http_raises(monkeypatch, tmp_path):
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "model.safetensors").symlink_to(tmp_path / "missing")
    fake = _install(monkeypatch, [("ok", str(broken)), ("ok", str(broken))])
    with pytest.raises(xf.DownloadStallError, match = "incomplete snapshot"):
        xf.snapshot_download_with_xet_fallback(DL_REPO, token = None)
    assert [c.disable_xet for c in fake.calls] == [False, True]


def test_child_weight_incomplete_snapshot_retries_over_http(monkeypatch, tmp_path):
    cfg_only = tmp_path / "cfg"
    cfg_only.mkdir()
    (cfg_only / "config.json").write_text("{}")
    complete = tmp_path / "complete"
    complete.mkdir()
    blob = tmp_path / "b"
    blob.write_bytes(b"x")
    (complete / "model.safetensors").symlink_to(blob)
    fake = _install(monkeypatch, [("ok", str(cfg_only)), ("ok", str(complete))])
    out = xf.snapshot_download_with_xet_fallback(DL_REPO, token = None)
    assert out == str(complete)
    assert [c.disable_xet for c in fake.calls] == [False, True]


def test_patterned_snapshot_without_weights_is_accepted(monkeypatch, tmp_path):
    cfg_only = tmp_path / "cfg"
    cfg_only.mkdir()
    (cfg_only / "config.json").write_text("{}")
    fake = _install(monkeypatch, [("ok", str(cfg_only))])
    out = xf.snapshot_download_with_xet_fallback(
        DL_REPO, token = None, allow_patterns = ["config.json"]
    )
    assert out == str(cfg_only) and len(fake.calls) == 1


def test_dataset_snapshot_without_weights_is_accepted(monkeypatch, tmp_path):
    files = tmp_path / "ds"
    files.mkdir()
    (files / "data.json").write_text("[]")
    fake = _install(monkeypatch, [("ok", str(files))])
    out = xf.snapshot_download_with_xet_fallback(DL_REPO, token = None, repo_type = "dataset")
    assert out == str(files) and len(fake.calls) == 1


def test_model_snapshot_with_weights_excluded_is_accepted(monkeypatch, tmp_path):
    cfg_only = tmp_path / "cfg"
    cfg_only.mkdir()
    (cfg_only / "config.json").write_text("{}")
    fake = _install(monkeypatch, [("ok", str(cfg_only))])
    out = xf.snapshot_download_with_xet_fallback(
        DL_REPO,
        token = None,
        ignore_patterns = [
            "*.safetensors", "*.bin", "*.h5", "*.msgpack", "*.gguf",
            "*.pt", "*.pth", "*.ckpt", "*.onnx", "*.pdparams", "*.index.json",
        ],
    )
    assert out == str(cfg_only) and len(fake.calls) == 1


def test_request_can_include_weights_unit():
    assert hcs.request_can_include_weights(None, None) is True
    assert hcs.request_can_include_weights(None, ["*.onnx", "*.h5", "*.msgpack", "*.gguf"]) is True
    assert hcs.request_can_include_weights(["config.json"], None) is False
    assert hcs.request_can_include_weights(
        None, ["*.safetensors", "*.bin", "*.h5", "*.msgpack", "*.gguf",
               "*.pt", "*.pth", "*.ckpt", "*.onnx", "*.pdparams", "*.index.json"]
    ) is False


def test_request_can_include_weights_index_json_only():
    assert hcs.request_can_include_weights(["*.json"], None) is False
    assert hcs.request_can_include_weights(["*.index.json"], None) is False
    assert hcs.request_can_include_weights(
        ["model.safetensors.index.json", "pytorch_model.bin.index.json"], None
    ) is False
    assert hcs.request_can_include_weights(["*.safetensors"], None) is True


def test_request_can_include_weights_path_qualified():
    assert hcs.request_can_include_weights(["checkpoint-10/*"], None) is True
    assert hcs.request_can_include_weights(["checkpoint-10/*.safetensors"], None) is True
    assert hcs.request_can_include_weights(["models/*.bin"], None) is True
    assert hcs.request_can_include_weights(["model-00002-of-00005.safetensors"], None) is True
    assert hcs.request_can_include_weights(["checkpoint-10/pytorch_model.bin"], None) is True
    assert hcs.request_can_include_weights(["checkpoint-*/*.safetensors"], None) is True
    assert hcs.request_can_include_weights(["checkpoint-10/config.json"], None) is False
    assert hcs.request_can_include_weights(["checkpoint-10/*.json"], None) is False
    assert hcs.request_can_include_weights(["checkpoint-*/tokenizer.json"], None) is False
    # The unsloth subfolder warmup shape: "<sub>/*" plus root aux files.
    assert hcs.request_can_include_weights(
        ["checkpoint-10/*", "config.json", "tokenizer.json"], None
    ) is True


def test_request_can_include_weights_path_qualified_custom_globs():
    assert hcs.request_can_include_weights(["checkpoint-10/lora_*.safetensors"], None) is True
    assert hcs.request_can_include_weights(["checkpoint-*/lora_*.bin"], None) is True
    assert hcs.request_can_include_weights(["models/custom_*.pt"], None) is True
    assert hcs.request_can_include_weights(["checkpoint-10/model-[0-9].safetensors"], None) is True
    assert hcs.request_can_include_weights(["checkpoint-10/tokenizer.json"], None) is False


def test_request_can_include_weights_empty_allow_list(tmp_path):
    assert hcs.request_can_include_weights([], None) is False
    assert hcs.request_can_include_weights(None, None) is True
    assert hcs.request_can_include_weights(None, []) is True
    assert hcs.request_can_include_weights([], []) is False
    snap = tmp_path / "snap"
    snap.mkdir()
    blob = tmp_path / "blob"
    blob.write_bytes(b"x")
    (snap / "model.safetensors").symlink_to(blob)
    assert hcs.snapshot_dir_is_complete(snap, allow_patterns = []) is False
    assert hcs.snapshot_dir_is_complete(snap, allow_patterns = None) is True


def test_request_can_include_weights_string_form():
    assert hcs.request_can_include_weights("checkpoint-10/*", None) is True
    assert hcs.request_can_include_weights("*.safetensors", None) is True
    assert hcs.request_can_include_weights("config.json", None) is False
    assert hcs.request_can_include_weights(None, "*.safetensors") is True
    assert hcs.request_can_include_weights(
        "config.json", ["*.safetensors", "*.bin", "*.pt", "*.pth", "*.gguf",
                        "*.h5", "*.msgpack", "*.ckpt", "*.onnx", "*.pdparams"]
    ) is False


def test_prepare_for_http_spares_active_sibling_partial(hf_cache):
    blobs = _blobs_dir(hf_cache, DL_REPO)
    stale = blobs / "stalled.incomplete"
    stale.write_bytes(b"\0" * 16)
    active = blobs / "sibling.incomplete"
    active.write_bytes(b"\0" * 16)
    old = time.time() - 600
    os.utime(stale, (old, old))
    _REAL_DEFAULT_PREPARE("model", DL_REPO, cache_dir = str(hf_cache))
    assert not stale.exists(), "stale partial should be purged for the HTTP resume"
    assert active.exists(), "an actively-written sibling partial must be preserved"


def test_snapshot_stall_then_http(monkeypatch):
    prepared = []
    monkeypatch.setattr(xf, "_default_prepare_for_http", lambda rt, rid, cache_dir = None, **k: prepared.append((rt, rid)))
    fake = _install(
        monkeypatch, [("stall", None), ("stall", None), ("ok", "/cache/snap-dir")]
    )
    out = xf.snapshot_download_with_xet_fallback(DL_REPO, token = None)
    assert out == "/cache/snap-dir"
    assert [c.kind for c in fake.calls] == ["snapshot"] * 3
    assert [c.disable_xet for c in fake.calls] == [False, False, True]
    assert prepared == [("model", DL_REPO)]


def test_force_download_skips_fast_path_and_threads(monkeypatch):
    def _snap(*a, **k):
        pytest.fail("force_download must not take the local_files_only fast path")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _snap)
    fake = _install(monkeypatch, [("ok", "/cache/snap-dir")])
    out = xf.snapshot_download_with_xet_fallback(DL_REPO, token = None, force_download = True)
    assert out == "/cache/snap-dir"
    assert len(fake.calls) == 1 and fake.calls[0].force_download is True


def test_force_download_file_skips_cache_probe(monkeypatch, tmp_path):
    cached = tmp_path / "cached.gguf"
    cached.write_bytes(b"\0" * 8)
    monkeypatch.setattr(huggingface_hub, "try_to_load_from_cache", lambda *a, **k: str(cached))
    fake = _install(monkeypatch, [("ok", "/cache/x")])
    out = xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None, force_download = True)
    assert out == "/cache/x"
    assert len(fake.calls) == 1 and fake.calls[0].force_download is True


# HF_HUB_DISABLE_XET is read at import: check in a new interpreter; huggingface_hub 3266 ignored it.
def _safe_path() -> str:
    import os

    return os.environ.get("PATH", "")


def test_disable_xet_constant_set_in_fresh_interpreter():
    code = (
        "from huggingface_hub import constants as c; "
        "import sys; sys.exit(0 if c.HF_HUB_DISABLE_XET is True else 17)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env = {"HF_HUB_DISABLE_XET": "1", "PATH": _safe_path()},
        capture_output = True,
        text = True,
    )
    assert proc.returncode == 0, (
        f"HF_HUB_DISABLE_XET=1 did not set constants.HF_HUB_DISABLE_XET=True "
        f"(rc={proc.returncode}): {proc.stderr}"
    )


def test_default_leaves_xet_enabled():
    code = (
        "from huggingface_hub import constants as c; "
        "import sys; sys.exit(0 if c.HF_HUB_DISABLE_XET is False else 17)"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env = {"PATH": _safe_path()},
        capture_output = True,
        text = True,
    )
    assert proc.returncode == 0, (
        f"without the env var, constants.HF_HUB_DISABLE_XET was not False "
        f"(rc={proc.returncode}): {proc.stderr}"
    )


def test_xet_availability_and_disable_helpers(monkeypatch):
    assert xf.child_should_disable_xet({"disable_xet": True}) is True
    assert xf.child_should_disable_xet({"disable_xet": False}) is False
    assert xf.child_should_disable_xet({}) is False

    for knob in ("UNSLOTH_DISABLE_XET", "UNSLOTH_STABLE_DOWNLOADS", "HF_HUB_DISABLE_XET"):
        for k in ("UNSLOTH_DISABLE_XET", "UNSLOTH_STABLE_DOWNLOADS", "HF_HUB_DISABLE_XET"):
            monkeypatch.delenv(k, raising = False)
        assert xf.xet_force_disabled() is False
        monkeypatch.setenv(knob, "1")
        assert xf.xet_force_disabled() is True, knob

    monkeypatch.setattr(xf.importlib.util, "find_spec", lambda name: object())
    assert xf.is_hf_xet_available() is True
    monkeypatch.setattr(xf.importlib.util, "find_spec", lambda name: None)
    assert xf.is_hf_xet_available() is False

    def _raise(name):
        raise ImportError("boom")

    monkeypatch.setattr(xf.importlib.util, "find_spec", _raise)
    assert xf.is_hf_xet_available() is False


def test_run_attempt_terminates_child_if_watchdog_start_raises(monkeypatch):
    rec = {"terminated": False}

    class _AliveProc:
        def __init__(self):
            self.pid = None  # None -> uses terminate(), not killpg
            self.exitcode = None
            self._alive = True

        def start(self):
            pass

        def is_alive(self):
            return self._alive

        def terminate(self):
            rec["terminated"] = True
            self._alive = False

        def kill(self):
            rec["terminated"] = True
            self._alive = False

        def join(self, timeout = None):
            pass

    class _Ctx:
        def Process(self, *, target = None, kwargs = None, daemon = None):
            return _AliveProc()

        def Queue(self):
            return _FakeQueue({"ok": True, "path": "/cache/x"})

    monkeypatch.setattr(xf, "_CTX", _Ctx())

    def _boom(*a, **k):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(xf, "start_watchdog", _boom)

    with pytest.raises(RuntimeError, match = "can't start new thread"):
        xf._run_download_attempt(
            DL_REPO, kind = "snapshot", params = {"repo_id": DL_REPO}, token = None,
            repo_type = "model", disable_xet = False, cancel_event = None,
            stall_timeout = 0.2, interval = 0.05, grace_period = 0.05, on_status = None,
        )
    assert rec["terminated"] is True


def test_requested_named_files_present_exact_request(tmp_path):
    snap = tmp_path / "snap"
    snap.mkdir()
    (snap / "config.json").write_text("{}")
    assert hcs.requested_named_files_present(snap, allow_patterns = ["tokenizer.json"]) is False
    (snap / "tokenizer.json").write_text("{}")
    assert hcs.requested_named_files_present(snap, allow_patterns = ["tokenizer.json"]) is True
    assert hcs.requested_named_files_present(snap, allow_patterns = ["tokenizer*", "vocab.txt"]) is True
    assert hcs.requested_named_files_present(snap) is True
    assert hcs.requested_named_files_present(
        snap, allow_patterns = ["tokenizer.json", "absent.json"], ignore_patterns = ["absent.json"]
    ) is True


def test_deterministic_oserror_type_preserved(monkeypatch):
    fake = _install(monkeypatch, [("error", "OSError: [Errno 28] No space left on device")])
    with pytest.raises(OSError, match = "No space left"):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert len(fake.calls) == 1, "a deterministic error must not trigger an HTTP fallback"


def test_unknown_error_falls_back_to_runtimeerror(monkeypatch):
    fake = _install(monkeypatch, [("error", "SomeWeirdError: kaboom")])
    with pytest.raises(RuntimeError, match = "kaboom"):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert len(fake.calls) == 1


def test_resolve_exception_class_maps_known_names():
    assert xf._resolve_exception_class("OSError") is OSError
    cls = xf._resolve_exception_class("RepositoryNotFoundError")
    assert cls is not None and issubclass(cls, BaseException)
    assert xf._resolve_exception_class("NotARealErrorType") is None


def test_error_type_preserved_when_constructor_needs_kwarg(monkeypatch):
    class PickyHubError(Exception):
        def __init__(self, message, *, response):
            super().__init__(message)
            self.response = response

    monkeypatch.setattr(
        xf, "_resolve_exception_class",
        lambda name: PickyHubError if name == "PickyHubError" else None,
    )
    fake = _install(monkeypatch, [("error", "PickyHubError: kaboom")])
    with pytest.raises(PickyHubError, match = "kaboom"):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert len(fake.calls) == 1, "a deterministic error must not trigger an HTTP fallback"


def test_instantiate_preserving_type_paths():
    class Plain(Exception):
        pass

    class Picky(Exception):
        def __init__(self, message, *, response):
            super().__init__(message)

    for cls in (Plain, Picky):
        exc = xf._instantiate_preserving_type(cls, "the message")
        assert isinstance(exc, cls)
        assert "the message" in str(exc)


def test_parse_errno():
    assert xf._parse_errno("OSError: [Errno 28] No space left on device") == 28
    assert xf._parse_errno("OSError: [Errno 122] Disk quota exceeded") == 122
    assert xf._parse_errno("OSError: some message with no errno") is None


def test_oserror_errno_preserved(monkeypatch):
    import errno as _errno

    fake = _install(monkeypatch, [("error", "OSError: [Errno 28] No space left on device")])
    with pytest.raises(OSError) as excinfo:
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert excinfo.value.errno == _errno.ENOSPC
    assert len(fake.calls) == 1, "a deterministic error must not trigger an HTTP fallback"


def test_oserror_subclass_errno_preserved(monkeypatch):
    import errno as _errno

    fake = _install(monkeypatch, [("error", "PermissionError: [Errno 13] Permission denied")])
    with pytest.raises(PermissionError) as excinfo:
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert excinfo.value.errno == _errno.EACCES
    assert "[Errno 13] [Errno 13]" not in str(excinfo.value)
    assert len(fake.calls) == 1, "a deterministic error must not trigger an HTTP fallback"


def test_raise_child_error_errno_only_for_builtin_oserror():
    """Only builtin OSError types get errno; subclasses like HfHubHTTPError must not."""
    with pytest.raises(FileNotFoundError) as excinfo:
        xf._raise_child_error("FileNotFoundError: [Errno 2] No such file or directory")
    assert excinfo.value.errno == 2

    class _FakeHubHTTPError(OSError):
        def __init__(self, message):
            super().__init__(message)

    orig = xf._resolve_exception_class
    try:
        xf._resolve_exception_class = (
            lambda name: _FakeHubHTTPError if name == "HfHubHTTPError" else orig(name)
        )
        with pytest.raises(_FakeHubHTTPError) as excinfo2:
            xf._raise_child_error("HfHubHTTPError: 500 Server Error [Errno 111] for url https://x")
        assert excinfo2.value.errno is None
    finally:
        xf._resolve_exception_class = orig


def test_failed_spawn_closes_result_queue(monkeypatch):
    closed = {"cancel_join": False, "close": False}

    class _FakeQueue:
        def cancel_join_thread(self):
            closed["cancel_join"] = True

        def close(self):
            closed["close"] = True

    class _FakeProc:
        def __init__(self, *a, **k):
            self.pid = None

        def start(self):
            raise OSError(errno.EAGAIN, "Resource temporarily unavailable")

    class _FakeCtx:
        def Queue(self):
            return _FakeQueue()

        def Process(self, *a, **k):
            return _FakeProc()

    monkeypatch.setattr(xf, "_CTX", _FakeCtx())
    with pytest.raises(OSError):
        xf._run_download_attempt(
            "owner/repo",
            kind = "snapshot",
            params = {},
            token = None,
            repo_type = "model",
            disable_xet = False,
            cancel_event = None,
            stall_timeout = 1.0,
            interval = 0.1,
            grace_period = 0.1,
            on_status = None,
        )
    assert closed["close"] is True
    assert closed["cancel_join"] is True


def test_disable_xet_read_under_spawn_lock(monkeypatch):
    seen = {}
    real = xf.xet_force_disabled

    def _spy():
        # A non-blocking acquire of this non-reentrant lock fails only if the read is under it.
        got = xf._SPAWN_ENV_LOCK.acquire(blocking = False)
        if got:
            xf._SPAWN_ENV_LOCK.release()
        seen["held"] = not got
        return real()

    monkeypatch.setattr(xf, "xet_force_disabled", _spy)
    monkeypatch.setattr(xf, "_run_download_attempt", lambda *a, **k: ("ok", "/tmp/warm"))
    out = xf._download_with_xet_fallback(
        repo_id = "owner/repo",
        label = "test",
        kind = "snapshot",
        params = {},
        token = None,
        repo_type = "model",
        cancel_event = None,
        stall_timeout = 1.0,
        interval = 0.1,
        grace_period = 0.1,
        on_status = None,
        prepare_for_http_fn = None,
    )
    assert out == "/tmp/warm"
    assert seen.get("held") is True


# The cache-skip check before download is strict; accepting a downloaded result is lenient.
def _mk_snapshot(tmp_path, name):
    blob = tmp_path / "_blob"
    if not blob.exists():
        blob.write_bytes(b"w")
    snap = tmp_path / name
    snap.mkdir()
    return snap, blob


def test_gate_fast_paths_canonical_single_file(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "single")
    (snap / "model.safetensors").symlink_to(blob)
    (snap / "config.json").write_text("{}")
    assert hcs.snapshot_dir_is_complete(snap) is True


def test_gate_fast_paths_canonical_sharded_with_index(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "shard")
    (snap / "model-00001-of-00002.safetensors").symlink_to(blob)
    (snap / "model-00002-of-00002.safetensors").symlink_to(blob)
    assert hcs.snapshot_dir_is_complete(snap) is False
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors",
                                   "b": "model-00002-of-00002.safetensors"}}))
    assert hcs.snapshot_dir_is_complete(snap) is True
    snap2, _ = _mk_snapshot(tmp_path, "shard2")
    (snap2 / "model-00001-of-00002.safetensors").symlink_to(blob)
    (snap2 / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors",
                                   "b": "model-00002-of-00002.safetensors"}}))
    assert hcs.snapshot_dir_is_complete(snap2) is False


def test_shard_index_with_non_string_value_is_incomplete(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "badindex")
    (snap / "model-00001-of-00002.safetensors").symlink_to(blob)
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": None}}))
    assert hcs._weight_shard_index_complete(snap / "model.safetensors.index.json") is False
    assert hcs.snapshot_dir_is_complete(snap) is False


def test_gate_defers_incomplete_preferred_index_masked_by_complete_bin(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "prefidx")
    (snap / "model-00001-of-00002.safetensors").symlink_to(blob)
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors",
                                   "b": "model-00002-of-00002.safetensors"}}))
    (snap / "pytorch_model.bin").symlink_to(blob)
    assert hcs.snapshot_dir_is_complete(snap) is False  # load prefers the incomplete safetensors
    assert hcs.snapshot_dir_is_complete(snap, ignore_patterns = ["*.safetensors"]) is True
    (snap / "model-00002-of-00002.safetensors").symlink_to(blob)
    assert hcs.snapshot_dir_is_complete(snap) is True


def test_gate_rejects_sharded_adapter_only_root_cache(tmp_path):
    assert hcs._is_canonical_weight_shard_index("adapter_model.safetensors.index.json") is False
    assert hcs._is_canonical_weight_shard_index("model.safetensors.index.json") is True
    assert hcs._is_canonical_weight_shard_index("pytorch_model.bin.index.json") is True
    snap, blob = _mk_snapshot(tmp_path, "adapteronly")
    (snap / "config.json").write_text("{}")
    (snap / "adapter_model-00001-of-00002.safetensors").symlink_to(blob)
    (snap / "adapter_model-00002-of-00002.safetensors").symlink_to(blob)
    (snap / "adapter_model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "adapter_model-00001-of-00002.safetensors",
                                   "b": "adapter_model-00002-of-00002.safetensors"}}))
    assert hcs.snapshot_dir_is_complete(snap) is False
    assert xf._cache_can_skip_download(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False


def test_gate_rejects_config_only(tmp_path):
    snap, _ = _mk_snapshot(tmp_path, "cfg")
    (snap / "config.json").write_text("{}")
    assert hcs.snapshot_dir_is_complete(snap) is False


def test_gate_rejects_diffusers_marker(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "diff")
    (snap / "model_index.json").write_text("{}")
    (snap / "model.safetensors").symlink_to(blob)
    assert hcs.snapshot_dir_is_complete(snap) is False


def test_gate_rejects_any_allow_pattern(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "pat")
    (snap / "model.safetensors").symlink_to(blob)
    assert hcs.snapshot_dir_is_complete(snap, allow_patterns = ["*.safetensors"]) is False
    assert hcs.snapshot_dir_is_complete(snap, allow_patterns = ["model.safetensors"]) is False


def test_gate_eligible_under_ignore_patterns(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "ign")
    (snap / "model.safetensors").symlink_to(blob)
    assert hcs.snapshot_dir_is_complete(snap, ignore_patterns = ["*/*.safetensors", "*/*.bin"]) is True
    assert hcs.snapshot_dir_is_complete(snap, ignore_patterns = ["*.onnx"]) is True
    # The real unsloth bare from_pretrained ignore list.
    unsloth_ignore = [
        "*.onnx", "*.h5", "*.msgpack", "*.tflite", "*.mlmodel", "*.gguf", "*.pt", "*.pth",
        "*.ckpt", "optimizer.*", "scheduler.*", "rng_state*", "trainer_state.json",
        "events.out.tfevents*", "*.bin",
        "*/*.safetensors", "*/*.bin", "*/*.h5", "*/*.msgpack", "*/*.pt", "*/*.pth",
    ]
    assert hcs.snapshot_dir_is_complete(snap, ignore_patterns = unsloth_ignore) is True


def test_gate_rejects_broken_symlink(tmp_path):
    snap, _ = _mk_snapshot(tmp_path, "broken")
    (snap / "model.safetensors").symlink_to(tmp_path / "_missing")
    assert hcs.snapshot_dir_is_complete(snap) is False


def test_request_can_include_weights_trim_semantics():
    r = hcs.request_can_include_weights
    assert r(None, None) is True
    assert r(None, ["*/*.safetensors", "*/*.bin"]) is True
    assert r(["*.safetensors"], None) is True
    assert r(["model.fp16.safetensors"], None) is True
    assert r(["unet/*"], None) is True
    assert r(["model.gguf"], None) is True
    assert r(["config.json", "tokenizer.json", "*.py"], None) is False
    assert r(["adapter_model*", "adapter_config.json"], None) is True
    assert r([], None) is False


def test_request_can_include_weights_partial_ignore_strip_is_weight_bearing():
    r = hcs.request_can_include_weights
    assert r(None, ["model.safetensors", "pytorch_model.bin"]) is True
    assert r(None, ["*.safetensors", "*.bin"]) is True
    all_formats = ["*.safetensors", "*.bin", "*.pt", "*.pth", "*.gguf", "*.ckpt",
                   "*.onnx", "*.msgpack", "*.h5", "*.pdparams"]
    assert r(None, all_formats) is False


def test_pre_download_skips_complete_model(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "m")
    (snap / "model.safetensors").symlink_to(blob)
    assert xf._cache_can_skip_download(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True


def test_pre_download_defers_variant_on_canonical_cache(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "var")
    (snap / "model.safetensors").symlink_to(blob)
    assert xf._cache_can_skip_download(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True
    assert xf._cache_can_skip_download(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False


def test_pre_download_defers_bin_only_when_safetensors_preferred(tmp_path):
    """The strict pre-download check defers a bin-only cache; post-download accepts it."""
    snap, blob = _mk_snapshot(tmp_path, "binonly")
    (snap / "config.json").write_text("{}")
    (snap / "pytorch_model.bin").symlink_to(blob)
    assert xf._cache_can_skip_download(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    assert xf._cache_can_skip_download(
        snap, repo_type = "model", allow_patterns = None,
        ignore_patterns = ["*.safetensors", "*.safetensors.index.json"]) is True
    (snap / "model.safetensors").symlink_to(blob)
    assert xf._cache_can_skip_download(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True
    snap2, blob2 = _mk_snapshot(tmp_path, "binonly_post")
    (snap2 / "config.json").write_text("{}")
    (snap2 / "pytorch_model.bin").symlink_to(blob2)
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True
    snap3, blob3 = _mk_snapshot(tmp_path, "binonly_sharded_post")
    (snap3 / "pytorch_model-00001-of-00002.bin").symlink_to(blob3)
    (snap3 / "pytorch_model-00002-of-00002.bin").symlink_to(blob3)
    (snap3 / "pytorch_model.bin.index.json").write_text(json.dumps(
        {"weight_map": {"a": "pytorch_model-00001-of-00002.bin",
                        "b": "pytorch_model-00002-of-00002.bin"}}))
    assert xf._download_result_usable(
        snap3, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True


def test_pre_download_does_not_skip_diffusers_but_post_accepts(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "diff")
    (snap / "model_index.json").write_text("{}")
    comp = snap / "unet"
    comp.mkdir()
    (comp / "diffusion_pytorch_model.safetensors").symlink_to(blob)
    assert xf._cache_can_skip_download(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True


def test_post_accepts_nonstandard_sharded_safetensors_names(tmp_path):
    """Issue #889: shard names like model.safetensors-00001-of-00002.safetensors must pass via the index."""
    shards = ["model.safetensors-00001-of-00002.safetensors",
              "model.safetensors-00002-of-00002.safetensors"]
    snap, blob = _mk_snapshot(tmp_path, "qwen35_nonstd")
    (snap / "config.json").write_text("{}")
    for s in shards:
        (snap / s).symlink_to(blob)
    (snap / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": shards[0], "b": shards[1]}}))
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True

    snap2, blob2 = _mk_snapshot(tmp_path, "qwen35_nonstd_missing")
    (snap2 / "config.json").write_text("{}")
    (snap2 / shards[0]).symlink_to(blob2)
    (snap2 / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": shards[0], "b": shards[1]}}))
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False

    snap3, blob3 = _mk_snapshot(tmp_path, "qwen35_standard")
    (snap3 / "config.json").write_text("{}")
    std = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    for s in std:
        (snap3 / s).symlink_to(blob3)
    (snap3 / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": std[0], "b": std[1]}}))
    assert xf._download_result_usable(
        snap3, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True


def test_pre_download_defers_sentence_transformers_missing_subfolder_weight(tmp_path):
    def _modules(*mods):
        return json.dumps([
            {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
            *mods,
        ])

    snap, blob = _mk_snapshot(tmp_path, "st_partial")
    (snap / "model.safetensors").symlink_to(blob)
    (snap / "modules.json").write_text(_modules(
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
        {"idx": 2, "name": "2", "path": "2_Dense", "type": "sentence_transformers.models.Dense"}))
    (snap / "1_Pooling").mkdir()
    (snap / "1_Pooling" / "config.json").write_text("{}")
    (snap / "2_Dense").mkdir()
    (snap / "2_Dense" / "config.json").write_text("{}")
    assert xf._cache_can_skip_download(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False

    (snap / "2_Dense" / "model.safetensors").symlink_to(blob)
    assert xf._cache_can_skip_download(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True

    snap2, blob2 = _mk_snapshot(tmp_path, "st_pooling_only")
    (snap2 / "model.safetensors").symlink_to(blob2)
    (snap2 / "modules.json").write_text(_modules(
        {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"}))
    (snap2 / "1_Pooling").mkdir()
    (snap2 / "1_Pooling" / "config.json").write_text("{}")
    assert xf._cache_can_skip_download(
        snap2, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True

    # The default load could fetch 2_Dense/model.safetensors over Xet, so bin-only defers.
    snap3, blob3 = _mk_snapshot(tmp_path, "st_dense_bin")
    (snap3 / "model.safetensors").symlink_to(blob3)
    (snap3 / "pytorch_model.bin").symlink_to(blob3)
    (snap3 / "modules.json").write_text(_modules(
        {"idx": 1, "name": "1", "path": "2_Dense", "type": "sentence_transformers.models.Dense"}))
    (snap3 / "2_Dense").mkdir()
    (snap3 / "2_Dense" / "pytorch_model.bin").symlink_to(blob3)
    assert xf._cache_can_skip_download(
        snap3, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    assert xf._cache_can_skip_download(
        snap3, repo_type = "model", allow_patterns = None,
        ignore_patterns = ["*.safetensors", "*.safetensors.index.json"]) is True


def test_post_download_rejects_sentence_transformers_missing_known_subfolder_weight(tmp_path):
    def _modules(*mods):
        return json.dumps([
            {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
            *mods,
        ])

    snap, blob = _mk_snapshot(tmp_path, "st_post_dense_missing")
    (snap / "model.safetensors").symlink_to(blob)
    (snap / "modules.json").write_text(_modules(
        {"idx": 1, "name": "1", "path": "2_Dense", "type": "sentence_transformers.models.Dense"}))
    (snap / "2_Dense").mkdir()
    (snap / "2_Dense" / "config.json").write_text("{}")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    (snap / "2_Dense" / "model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True

    # Post-download must not reject an unknown module type that has no weight.
    snap2, blob2 = _mk_snapshot(tmp_path, "st_post_unknown_weightless")
    (snap2 / "model.safetensors").symlink_to(blob2)
    (snap2 / "modules.json").write_text(_modules(
        {"idx": 1, "name": "1", "path": "3_Custom", "type": "my_pkg.CustomWeightless"}))
    (snap2 / "3_Custom").mkdir()
    (snap2 / "3_Custom" / "config.json").write_text("{}")
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True


def test_post_download_rejects_config_only_model(tmp_path):
    snap, _ = _mk_snapshot(tmp_path, "cfg")
    (snap / "config.json").write_text("{}")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False


def test_post_download_rejects_ignored_only_format(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "ignfmt")
    (snap / "pytorch_model.bin").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = ["*.bin"]) is False
    (snap / "model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = ["*.bin"]) is True


def test_post_download_rejects_canonical_only_for_variant(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "varpost")
    (snap / "model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False
    (snap / "model.fp16.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True
    snap2, blob2 = _mk_snapshot(tmp_path, "varshard")
    (snap2 / "model.fp16-00001-of-00002.safetensors").symlink_to(blob2)
    (snap2 / "model.fp16-00002-of-00002.safetensors").symlink_to(blob2)
    (snap2 / "model.safetensors.index.fp16.json").write_text(json.dumps(
        {"weight_map": {"a": "model.fp16-00001-of-00002.safetensors",
                        "b": "model.fp16-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True


def test_post_accepts_nonstandard_sharded_variant_names(tmp_path):
    """Variant analog of #889: non-standard shard names are found only through the variant index."""
    shards = ["model.fp16.safetensors-00001-of-00002.safetensors",
              "model.fp16.safetensors-00002-of-00002.safetensors"]
    snap, blob = _mk_snapshot(tmp_path, "varnonstd")
    (snap / "config.json").write_text("{}")
    for s in shards:
        (snap / s).symlink_to(blob)
    (snap / "model.safetensors.index.fp16.json").write_text(json.dumps(
        {"weight_map": {"a": shards[0], "b": shards[1]}}))
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True

    snap2, blob2 = _mk_snapshot(tmp_path, "varnonstd_missing")
    (snap2 / "config.json").write_text("{}")
    (snap2 / shards[0]).symlink_to(blob2)
    (snap2 / "model.safetensors.index.fp16.json").write_text(json.dumps(
        {"weight_map": {"a": shards[0], "b": shards[1]}}))
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False

    snap3, blob3 = _mk_snapshot(tmp_path, "varnonstd_ignored")
    (snap3 / "config.json").write_text("{}")
    for s in shards:
        (snap3 / s).symlink_to(blob3)
    (snap3 / "model.safetensors.index.fp16.json").write_text(json.dumps(
        {"weight_map": {"a": shards[0], "b": shards[1]}}))
    assert xf._download_result_usable(
        snap3, repo_type = "model", allow_patterns = None, ignore_patterns = ["*.safetensors"],
        variant = "fp16") is False


def test_post_download_rejects_patterned_canonical_only_for_variant(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "subvar")
    sub = snap / "weights"
    sub.mkdir()
    (sub / "model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["weights/*"], ignore_patterns = None,
        variant = "fp16") is False
    (sub / "model.fp16.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["weights/*"], ignore_patterns = None,
        variant = "fp16") is True
    snap2, blob2 = _mk_snapshot(tmp_path, "subvarshard")
    sub2 = snap2 / "weights"
    sub2.mkdir()
    (sub2 / "model.fp16-00001-of-00002.safetensors").symlink_to(blob2)
    (sub2 / "model.fp16-00002-of-00002.safetensors").symlink_to(blob2)
    (sub2 / "model.safetensors.index.fp16.json").write_text(json.dumps(
        {"weight_map": {"a": "model.fp16-00001-of-00002.safetensors",
                        "b": "model.fp16-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = ["weights/*"], ignore_patterns = None,
        variant = "fp16") is True
    snap2b, blob2b = _mk_snapshot(tmp_path, "subvarshard_lone")
    (snap2b / "weights").mkdir()
    (snap2b / "weights" / "model.fp16-00001-of-00002.safetensors").symlink_to(blob2b)
    assert xf._download_result_usable(
        snap2b, repo_type = "model", allow_patterns = ["weights/*"], ignore_patterns = None,
        variant = "fp16") is False
    snap3, blob3 = _mk_snapshot(tmp_path, "subvaroos")
    (snap3 / "model.fp16.safetensors").symlink_to(blob3)
    (snap3 / "weights").mkdir()
    (snap3 / "weights" / "model.safetensors").symlink_to(blob3)
    assert xf._download_result_usable(
        snap3, repo_type = "model", allow_patterns = ["weights/*"], ignore_patterns = None,
        variant = "fp16") is False


def test_post_download_rejects_variant_only_diffusers_for_plain_load(tmp_path):
    def _mi(**comps):
        data = {"_class_name": "StableDiffusionPipeline", "_diffusers_version": "0.21.0"}
        data.update(comps)
        return json.dumps(data)

    snap, blob = _mk_snapshot(tmp_path, "plainvaronly")
    (snap / "model_index.json").write_text(
        _mi(unet = ["diffusers", "UNet2DConditionModel"], vae = ["diffusers", "AutoencoderKL"]))
    for comp in ("unet", "vae"):
        (snap / comp).mkdir()
        (snap / comp / "diffusion_pytorch_model.fp16.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None, variant = None) is False
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True
    snap2, blob2 = _mk_snapshot(tmp_path, "plaincomplete")
    (snap2 / "model_index.json").write_text(
        _mi(unet = ["diffusers", "UNet2DConditionModel"], vae = ["diffusers", "AutoencoderKL"]))
    for comp in ("unet", "vae"):
        (snap2 / comp).mkdir()
        (snap2 / comp / "diffusion_pytorch_model.safetensors").symlink_to(blob2)
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = None, ignore_patterns = None, variant = None) is True
    (snap2 / "unet" / "diffusion_pytorch_model.fp16.safetensors").symlink_to(blob2)
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = None, ignore_patterns = None, variant = None) is True


def test_post_download_rejects_incomplete_sharded_glob(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "shardglob")
    (snap / "model-00001-of-00002.safetensors").symlink_to(blob)
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors",
                                   "b": "model-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["*.safetensors"], ignore_patterns = None) is False
    (snap / "model-00002-of-00002.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["*.safetensors"], ignore_patterns = None) is True


def test_post_download_accepts_patterned_with_coresident_partial_canonical_shards(tmp_path):
    def _partial_base_shards(snap, blob):
        (snap / "model-00001-of-00002.safetensors").symlink_to(blob)
        (snap / "model-00002-of-00002.safetensors").symlink_to(snap / "MISSING")
        (snap / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {"a": "model-00001-of-00002.safetensors",
                            "b": "model-00002-of-00002.safetensors"}}))
    snap, blob = _mk_snapshot(tmp_path, "adapter_coresident")
    (snap / "adapter_model.safetensors").symlink_to(blob)
    (snap / "adapter_config.json").write_text("{}")
    _partial_base_shards(snap, blob)
    assert xf._download_result_usable(
        snap, repo_type = "model",
        allow_patterns = ["adapter_model.safetensors", "adapter_config.json", "*.json"],
        ignore_patterns = None) is True
    snap2, blob2 = _mk_snapshot(tmp_path, "gguf_coresident")
    (snap2 / "model.Q4_K_M.gguf").symlink_to(blob2)
    (snap2 / "config.json").write_text("{}")
    _partial_base_shards(snap2, blob2)
    assert xf._download_result_usable(
        snap2, repo_type = "model",
        allow_patterns = ["model.Q4_K_M.gguf", "config.json", "*.json"],
        ignore_patterns = None) is True
    snap3, blob3 = _mk_snapshot(tmp_path, "glob_still_gated")
    _partial_base_shards(snap3, blob3)
    assert xf._download_result_usable(
        snap3, repo_type = "model", allow_patterns = ["*.safetensors"], ignore_patterns = None) is False


def test_post_download_rejects_incomplete_ignored_format_shards(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "ignored_format_shards")
    (snap / "model-00001-of-00002.safetensors").symlink_to(blob)
    (snap / "model-00002-of-00002.safetensors").symlink_to(blob)
    (snap / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors"}}))
    (snap / "pytorch_model-00001-of-00002.bin").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None,
        ignore_patterns = ["*.safetensors"]) is False
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = ["*.bin"]) is True


def test_post_download_rejects_incomplete_variant_shards(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "variant_incomplete")
    (snap / "model.fp16-00001-of-00002.safetensors").symlink_to(blob)
    (snap / "model.safetensors.index.fp16.json").write_text(json.dumps(
        {"weight_map": {"a": "model.fp16-00001-of-00002.safetensors",
                        "b": "model.fp16-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False
    snap_noidx, blob_ni = _mk_snapshot(tmp_path, "variant_no_index")
    (snap_noidx / "model.fp16-00001-of-00002.safetensors").symlink_to(blob_ni)
    assert xf._download_result_usable(
        snap_noidx, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False
    (snap / "model.fp16-00002-of-00002.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True
    snap2, blob2 = _mk_snapshot(tmp_path, "variant_single")
    (snap2 / "model.fp16.safetensors").symlink_to(blob2)
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True


def test_post_download_accepts_exact_named_shard_subset(tmp_path):
    """The whole-checkpoint shard gate applies only to globbed requests, not exact-named files."""
    snap, blob = _mk_snapshot(tmp_path, "exact_shard_present")
    (snap / "model-00001-of-00002.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model",
        allow_patterns = ["model-00001-of-00002.safetensors"], ignore_patterns = None) is True
    snap2, _ = _mk_snapshot(tmp_path, "exact_shard_absent")
    (snap2 / "config.json").write_text("{}")
    assert xf._download_result_usable(
        snap2, repo_type = "model",
        allow_patterns = ["model-00001-of-00002.safetensors"], ignore_patterns = None) is False


def test_post_download_accepts_from_tf_flax_weights(tmp_path):
    ig = ["*.safetensors", "*.safetensors.index.json", "*.bin", "*.bin.index.json"]
    for wt in ("tf_model.h5", "flax_model.msgpack"):
        snap, blob = _mk_snapshot(tmp_path, f"tf_{wt}")
        (snap / wt).symlink_to(blob)
        (snap / "config.json").write_text("{}")
        assert xf._download_result_usable(
            snap, repo_type = "model", allow_patterns = None, ignore_patterns = ig) is True
    snap, _ = _mk_snapshot(tmp_path, "tf_none")
    (snap / "config.json").write_text("{}")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = ig) is False
    snap, blob = _mk_snapshot(tmp_path, "stray_h5")
    (snap / "tf_model.h5").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False


def test_post_download_checks_sharded_tf_flax_completeness(tmp_path):
    ig = ["*.safetensors", "*.safetensors.index.json", "*.bin", "*.bin.index.json"]
    for base, ext in (("tf_model", "h5"), ("flax_model", "msgpack")):
        idx = json.dumps({"weight_map": {"a": f"{base}-00001-of-00002.{ext}",
                                         "b": f"{base}-00002-of-00002.{ext}"}})
        snap, blob = _mk_snapshot(tmp_path, f"tfshard_ok_{base}")
        (snap / f"{base}-00001-of-00002.{ext}").symlink_to(blob)
        (snap / f"{base}-00002-of-00002.{ext}").symlink_to(blob)
        (snap / f"{base}.{ext}.index.json").write_text(idx)
        assert xf._download_result_usable(
            snap, repo_type = "model", allow_patterns = None, ignore_patterns = ig) is True
        snap2, blob2 = _mk_snapshot(tmp_path, f"tfshard_missing_{base}")
        (snap2 / f"{base}-00001-of-00002.{ext}").symlink_to(blob2)
        (snap2 / f"{base}.{ext}.index.json").write_text(idx)
        assert xf._download_result_usable(
            snap2, repo_type = "model", allow_patterns = None, ignore_patterns = ig) is False
        snap3, blob3 = _mk_snapshot(tmp_path, f"tfshard_lone_{base}")
        (snap3 / f"{base}-00001-of-00002.{ext}").symlink_to(blob3)
        assert xf._download_result_usable(
            snap3, repo_type = "model", allow_patterns = None, ignore_patterns = ig) is False


def test_post_download_checks_explicit_checkpoint_shard_completeness(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "ckpt_lone")
    (snap / "checkpoint-7").mkdir()
    (snap / "checkpoint-7" / "model-00001-of-00002.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["checkpoint-7/*"], ignore_patterns = None) is False
    snap2, blob2 = _mk_snapshot(tmp_path, "ckpt_complete")
    (snap2 / "checkpoint-7").mkdir()
    (snap2 / "checkpoint-7" / "model-00001-of-00002.safetensors").symlink_to(blob2)
    (snap2 / "checkpoint-7" / "model-00002-of-00002.safetensors").symlink_to(blob2)
    (snap2 / "checkpoint-7" / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = ["checkpoint-7/*"], ignore_patterns = None) is True
    snap3, blob3 = _mk_snapshot(tmp_path, "ckpt_leftover")
    (snap3 / "unet").mkdir()
    (snap3 / "unet" / "diffusion_pytorch_model.safetensors").symlink_to(blob3)
    (snap3 / "checkpoint-7").mkdir()
    (snap3 / "checkpoint-7" / "model-00001-of-00002.safetensors").symlink_to(blob3)  # lone, but not read
    assert xf._download_result_usable(
        snap3, repo_type = "model", allow_patterns = ["unet/*"], ignore_patterns = None) is True
    # The checkpoint scope check matches a checkpoint dir at any leading path segment.
    snap4, blob4 = _mk_snapshot(tmp_path, "ckpt_nested")
    (snap4 / "foo" / "checkpoint-7").mkdir(parents = True)
    (snap4 / "foo" / "checkpoint-7" / "model-00001-of-00002.safetensors").symlink_to(blob4)
    assert xf._download_result_usable(
        snap4, repo_type = "model",
        allow_patterns = ["foo/checkpoint-7/*"], ignore_patterns = None) is False


def test_post_download_accepts_exact_named_variant_shard_subset(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "exact_var_shard")
    (snap / "model.fp16-00001-of-00002.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model",
        allow_patterns = ["model.fp16-00001-of-00002.safetensors"], ignore_patterns = None,
        variant = "fp16") is True
    snap2, _ = _mk_snapshot(tmp_path, "exact_var_absent")
    (snap2 / "config.json").write_text("{}")
    assert xf._download_result_usable(
        snap2, repo_type = "model",
        allow_patterns = ["model.fp16-00001-of-00002.safetensors"], ignore_patterns = None,
        variant = "fp16") is False


def test_post_download_rejects_patterned_incomplete_variant_shards(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "pat_var_incomplete")
    (snap / "model.fp16-00001-of-00002.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["*.safetensors"], ignore_patterns = None,
        variant = "fp16") is False
    (snap / "model.fp16-00002-of-00002.safetensors").symlink_to(blob)
    (snap / "model.safetensors.index.fp16.json").write_text(json.dumps(
        {"weight_map": {"a": "model.fp16-00001-of-00002.safetensors",
                        "b": "model.fp16-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["*.safetensors"], ignore_patterns = None,
        variant = "fp16") is True


def test_post_download_applies_ignore_to_diffusers_components(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "diff_ignore")
    (snap / "model_index.json").write_text("{}")
    (snap / "unet").mkdir()
    (snap / "unet" / "diffusion_pytorch_model.bin").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = ["*.bin"]) is False
    (snap / "unet" / "diffusion_pytorch_model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = ["*.bin"]) is True


def test_post_download_rejects_index_only_sharded_masked_by_bin(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "index_only")
    (snap / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors"}}))
    (snap / "pytorch_model.bin").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = ["*.safetensors"]) is True


def test_post_download_patterned_shard_check_honors_ignore(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "pat_ignore")
    (snap / "model-00001-of-00002.safetensors").symlink_to(blob)
    (snap / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors"}}))
    (snap / "pytorch_model.bin").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["*"], ignore_patterns = ["*.safetensors"]) is True


def test_post_download_variant_root_shard_check_scoped_to_selection(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "var_scope")
    (snap / "unet").mkdir()
    (snap / "unet" / "model.fp16.safetensors").symlink_to(blob)
    (snap / "model.fp16-00001-of-00002.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["unet/*"], ignore_patterns = None,
        variant = "fp16") is True
    snap2, blob2 = _mk_snapshot(tmp_path, "var_scope_glob")
    (snap2 / "model.fp16-00001-of-00002.safetensors").symlink_to(blob2)
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = ["*.safetensors"], ignore_patterns = None,
        variant = "fp16") is False


def test_post_download_root_variant_weight_honors_ignore(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "var_ignore")
    (snap / "model.fp16.bin").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = ["*.bin"],
        variant = "fp16") is False
    (snap / "model.fp16.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = ["*.bin"],
        variant = "fp16") is True


def test_post_download_variant_shard_check_honors_ignore(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "var_shard_ignore")
    (snap / "model.fp16.safetensors").symlink_to(blob)
    (snap / "model.fp16-00001-of-00002.bin").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = ["*.bin"],
        variant = "fp16") is True
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True


def test_post_download_rejects_variant_index_only_masked_by_bin(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "var_index_only")
    (snap / "model.safetensors.index.fp16.json").write_text(json.dumps(
        {"weight_map": {"a": "model.fp16-00001-of-00002.safetensors",
                        "b": "model.fp16-00002-of-00002.safetensors"}}))
    (snap / "pytorch_model.fp16.bin").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = ["*.safetensors"],
        variant = "fp16") is True


def test_post_download_rejects_incomplete_sharded_adapter(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "adapter_incomplete")
    (snap / "adapter_config.json").write_text("{}")
    (snap / "adapter_model-00001-of-00002.safetensors").symlink_to(blob)
    (snap / "adapter_model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "adapter_model-00001-of-00002.safetensors",
                        "b": "adapter_model-00002-of-00002.safetensors"}}))
    allow = ["adapter_config.json", "adapter_model*"]
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = allow, ignore_patterns = None) is False
    (snap / "adapter_model-00002-of-00002.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = allow, ignore_patterns = None) is True


def test_post_download_rejects_incomplete_component_subfolder_shards(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "component_incomplete")
    (snap / "unet").mkdir()
    (snap / "unet" / "diffusion_pytorch_model-00001-of-00002.safetensors").symlink_to(blob)
    (snap / "unet" / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "diffusion_pytorch_model-00001-of-00002.safetensors",
                        "b": "diffusion_pytorch_model-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["unet/*"], ignore_patterns = None) is False
    (snap / "unet" / "diffusion_pytorch_model-00002-of-00002.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["unet/*"], ignore_patterns = None) is True


def test_post_download_rejects_gguf_only_default_load(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "gguf_only")
    (snap / "model.Q4_K_M.gguf").symlink_to(blob)
    (snap / "config.json").write_text("{}")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    (snap / "model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True


def test_post_download_rejects_adapter_variant_for_default_variant_load(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "adapter_variant_only")
    (snap / "adapter_model.fp16.safetensors").symlink_to(blob)
    (snap / "adapter_config.json").write_text("{}")
    (snap / "config.json").write_text("{}")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False
    (snap / "model.fp16.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True


def test_post_download_accepts_complete_diffusers_variant(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "diffusers_variant")
    (snap / "model_index.json").write_text("{}")
    (snap / "unet").mkdir()
    (snap / "unet" / "config.json").write_text("{}")
    (snap / "unet" / "diffusion_pytorch_model.fp16.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True
    snap2, blob2 = _mk_snapshot(tmp_path, "diffusers_variant_missing")
    (snap2 / "model_index.json").write_text("{}")
    (snap2 / "unet").mkdir()
    (snap2 / "unet" / "diffusion_pytorch_model.safetensors").symlink_to(blob2)
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False


def test_post_download_rejects_incomplete_diffusers_component_shards_unpatterned(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "diffusers_comp_incomplete")
    (snap / "model_index.json").write_text("{}")
    (snap / "unet").mkdir()
    (snap / "unet" / "config.json").write_text("{}")
    (snap / "unet" / "diffusion_pytorch_model-00001-of-00002.safetensors").symlink_to(blob)
    (snap / "unet" / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "diffusion_pytorch_model-00001-of-00002.safetensors",
                        "b": "diffusion_pytorch_model-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    (snap / "unet" / "diffusion_pytorch_model-00002-of-00002.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True
    snapv, blobv = _mk_snapshot(tmp_path, "diffusers_comp_variant_incomplete")
    (snapv / "model_index.json").write_text("{}")
    (snapv / "unet").mkdir()
    (snapv / "unet" / "diffusion_pytorch_model.fp16-00001-of-00002.safetensors").symlink_to(blobv)
    (snapv / "unet" / "diffusion_pytorch_model.safetensors.index.fp16.json").write_text(json.dumps(
        {"weight_map": {"a": "diffusion_pytorch_model.fp16-00001-of-00002.safetensors",
                        "b": "diffusion_pytorch_model.fp16-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snapv, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False
    (snapv / "unet" / "diffusion_pytorch_model.fp16-00002-of-00002.safetensors").symlink_to(blobv)
    assert xf._download_result_usable(
        snapv, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True


def test_post_accepts_nonstandard_sharded_diffusers_component_names(tmp_path):
    """Issue #889: diffusers shard names may keep the format suffix mid-name, listed by the component index."""
    shards = ["diffusion_pytorch_model.safetensors-00001-of-00002.safetensors",
              "diffusion_pytorch_model.safetensors-00002-of-00002.safetensors"]

    def _pipe(name, present, index_name = "diffusion_pytorch_model.safetensors.index.json", weight_map = None):
        snap, blob = _mk_snapshot(tmp_path, name)
        (snap / "model_index.json").write_text(json.dumps(
            {"_class_name": "StableDiffusionPipeline",
             "unet": ["diffusers", "UNet2DConditionModel"], "vae": ["diffusers", "AutoencoderKL"]}))
        (snap / "unet").mkdir()
        (snap / "unet" / "config.json").write_text("{}")
        for s in present:
            (snap / "unet" / s).symlink_to(blob)
        (snap / "unet" / index_name).write_text(json.dumps(
            {"weight_map": weight_map or {"a": shards[0], "b": shards[1]}}))
        (snap / "vae").mkdir()
        (snap / "vae" / "config.json").write_text("{}")
        (snap / "vae" / "diffusion_pytorch_model.safetensors").symlink_to(blob)
        return snap

    assert xf._download_result_usable(
        _pipe("diff_nonstd", shards), repo_type = "model", allow_patterns = None,
        ignore_patterns = None) is True
    assert xf._download_result_usable(
        _pipe("diff_nonstd_missing", shards[:1]), repo_type = "model", allow_patterns = None,
        ignore_patterns = None) is False
    assert xf._download_result_usable(
        _pipe("diff_nonstd_ignored", shards), repo_type = "model", allow_patterns = None,
        ignore_patterns = ["*.safetensors"]) is False
    vshards = ["diffusion_pytorch_model.fp16.safetensors-00001-of-00002.safetensors",
               "diffusion_pytorch_model.fp16.safetensors-00002-of-00002.safetensors"]
    assert xf._download_result_usable(
        _pipe("diff_nonstd_variant", vshards, index_name = "diffusion_pytorch_model.safetensors.index.fp16.json",
              weight_map = {"a": vshards[0], "b": vshards[1]}),
        repo_type = "model", allow_patterns = None, ignore_patterns = None, variant = "fp16") is True


def test_diffusers_component_index_review_hardening(tmp_path):
    nonstd = ["diffusion_pytorch_model.safetensors-00001-of-00002.safetensors",
              "diffusion_pytorch_model.safetensors-00002-of-00002.safetensors"]

    def _pipe(name, unet_shards, unet_index = "diffusion_pytorch_model.safetensors.index.json",
              vae_name = "diffusion_pytorch_model.safetensors"):
        snap, blob = _mk_snapshot(tmp_path, name)
        (snap / "model_index.json").write_text(json.dumps(
            {"_class_name": "StableDiffusionPipeline",
             "unet": ["diffusers", "UNet2DConditionModel"], "vae": ["diffusers", "AutoencoderKL"]}))
        (snap / "unet").mkdir()
        (snap / "unet" / "config.json").write_text("{}")
        for s in unet_shards:
            (snap / "unet" / s).symlink_to(blob)
        if unet_index is not None:
            (snap / "unet" / unet_index).write_text(json.dumps(
                {"weight_map": {"a": nonstd[0], "b": nonstd[1]}}))
        (snap / "vae").mkdir()
        (snap / "vae" / "config.json").write_text("{}")
        (snap / "vae" / vae_name).symlink_to(blob)
        return snap

    assert xf._download_result_usable(
        _pipe("hard_ignore", nonstd), repo_type = "model", allow_patterns = None,
        ignore_patterns = ["unet/diffusion_pytorch_model*"]) is False
    assert xf._download_result_usable(
        _pipe("hard_sidecar", nonstd, unet_index = "diffusion_pytorch_model.safetensors.index.fp16.extra.json"),
        repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    assert xf._download_result_usable(
        _pipe("hard_var_missing", nonstd[:1], vae_name = "diffusion_pytorch_model.fp16.safetensors"),
        repo_type = "model", allow_patterns = None, ignore_patterns = None, variant = "fp16") is False
    assert xf._download_result_usable(
        _pipe("hard_var_complete", nonstd, vae_name = "diffusion_pytorch_model.fp16.safetensors"),
        repo_type = "model", allow_patterns = None, ignore_patterns = None, variant = "fp16") is True


def test_post_download_single_safetensors_beats_stale_index(tmp_path):
    """A single model.safetensors is probed before the index, so a stale index is harmless."""
    snap, blob = _mk_snapshot(tmp_path, "single_beats_index")
    (snap / "config.json").write_text("{}")
    (snap / "model.safetensors").symlink_to(blob)
    (snap / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True
    assert hcs.snapshot_dir_is_complete(snap) is True
    snap2, _ = _mk_snapshot(tmp_path, "stale_index_only")
    (snap2 / "config.json").write_text("{}")
    (snap2 / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False


def test_post_download_rejects_noncanonical_root_weight_for_default_load(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "noncanonical")
    (snap / "config.json").write_text("{}")
    (snap / "consolidated.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    (snap / "model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True


def test_diffusers_component_check_scoped_to_declared_components(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "declared_scope")
    (snap / "model_index.json").write_text(json.dumps(
        {"_class_name": "StableDiffusionPipeline",
         "unet": ["diffusers", "UNet2DConditionModel"], "vae": ["diffusers", "AutoencoderKL"]}))
    for comp in ("unet", "vae"):
        (snap / comp).mkdir()
        (snap / comp / "config.json").write_text("{}")
        (snap / comp / "diffusion_pytorch_model.safetensors").symlink_to(blob)
    (snap / "controlnet").mkdir()
    (snap / "controlnet" / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "diffusion_pytorch_model-00001-of-00002.safetensors",
                        "b": "diffusion_pytorch_model-00002-of-00002.safetensors"}}))
    (snap / "controlnet" / "diffusion_pytorch_model-00001-of-00002.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True
    snap2, blob2 = _mk_snapshot(tmp_path, "declared_incomplete")
    (snap2 / "model_index.json").write_text(json.dumps(
        {"_class_name": "P", "unet": ["diffusers", "UNet2DConditionModel"]}))
    (snap2 / "unet").mkdir()
    (snap2 / "unet" / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "diffusion_pytorch_model-00001-of-00002.safetensors",
                        "b": "diffusion_pytorch_model-00002-of-00002.safetensors"}}))
    (snap2 / "unet" / "diffusion_pytorch_model-00001-of-00002.safetensors").symlink_to(blob2)
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False


def test_post_download_variant_presence_requires_canonical_name(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "var_noncanonical")
    (snap / "config.json").write_text("{}")
    (snap / "consolidated.fp16.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False
    snap_dot, blob_dot = _mk_snapshot(tmp_path, "var_dotinfix")
    (snap_dot / "config.json").write_text("{}")
    (snap_dot / "model-00001-of-00001.fp16.safetensors").symlink_to(blob_dot)  # not a name tf reads
    assert xf._download_result_usable(
        snap_dot, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False
    (snap / "model.fp16.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True


def test_post_download_rejects_selected_shard_without_index(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "adapter_lone_shard")
    (snap / "config.json").write_text("{}")
    (snap / "adapter_config.json").write_text("{}")
    (snap / "adapter_model-00001-of-00002.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["adapter_model*", "adapter_config.json"],
        ignore_patterns = None) is False
    (snap / "adapter_model-00002-of-00002.safetensors").symlink_to(blob)
    (snap / "adapter_model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "adapter_model-00001-of-00002.safetensors",
                        "b": "adapter_model-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["adapter_model*", "adapter_config.json"],
        ignore_patterns = None) is True
    snap2, blob2 = _mk_snapshot(tmp_path, "unet_lone_shard")
    (snap2 / "unet").mkdir()
    (snap2 / "unet" / "config.json").write_text("{}")
    (snap2 / "unet" / "diffusion_pytorch_model-00001-of-00002.safetensors").symlink_to(blob2)
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = ["unet/*"], ignore_patterns = None) is False


def test_post_download_diffusers_presence_scoped_to_declared(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "diffusers_undeclared_only")
    (snap / "model_index.json").write_text(json.dumps(
        {"_class_name": "P", "unet": ["diffusers", "U"], "vae": ["diffusers", "V"]}))
    (snap / "controlnet").mkdir()
    (snap / "controlnet" / "diffusion_pytorch_model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    for comp in ("unet", "vae"):
        (snap / comp).mkdir()
        (snap / comp / "diffusion_pytorch_model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True


def test_post_download_diffusers_variant_presence_scoped_to_declared(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "diffusers_variant_undeclared_only")
    (snap / "model_index.json").write_text(json.dumps(
        {"_class_name": "P", "unet": ["diffusers", "U"], "vae": ["diffusers", "V"]}))
    (snap / "controlnet").mkdir()
    (snap / "controlnet" / "diffusion_pytorch_model.fp16.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False
    for comp in ("unet", "vae"):
        (snap / comp).mkdir()
        (snap / comp / "diffusion_pytorch_model.fp16.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True


def test_post_download_rejects_diffusers_missing_declared_component(tmp_path):
    """Accepting a missing component lets the pipeline load fetch it over un-killable Xet."""
    def _mi():
        return json.dumps({
            "_class_name": "StableDiffusionPipeline",
            "unet": ["diffusers", "UNet2DConditionModel"],
            "vae": ["diffusers", "AutoencoderKL"],
            "text_encoder": ["transformers", "CLIPTextModel"],
            "scheduler": ["diffusers", "PNDMScheduler"],
            "tokenizer": ["transformers", "CLIPTokenizer"],
            "safety_checker": [None, None],
        })

    def _model_comp(root, name, blob, *, weight = True, variant = None):
        d = root / name
        d.mkdir()
        (d / "config.json").write_text("{}")
        if weight:
            w = "diffusion_pytorch_model.safetensors" if variant is None \
                else f"diffusion_pytorch_model.{variant}.safetensors"
            (d / w).symlink_to(blob)

    def _weightless(root, name):
        d = root / name
        d.mkdir()
        # A *_config.json sidecar, not a plain config.json, so no weight is required.
        (d / f"{name}_config.json").write_text("{}")

    snap, blob = _mk_snapshot(tmp_path, "diff_missing_vae")
    (snap / "model_index.json").write_text(_mi())
    _model_comp(snap, "unet", blob)
    _model_comp(snap, "text_encoder", blob)
    _weightless(snap, "scheduler")
    _weightless(snap, "tokenizer")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False

    snap2, blob2 = _mk_snapshot(tmp_path, "diff_vae_config_only")
    (snap2 / "model_index.json").write_text(_mi())
    _model_comp(snap2, "unet", blob2)
    _model_comp(snap2, "text_encoder", blob2)
    _model_comp(snap2, "vae", blob2, weight = False)
    _weightless(snap2, "scheduler")
    _weightless(snap2, "tokenizer")
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False

    snap3, blob3 = _mk_snapshot(tmp_path, "diff_complete")
    (snap3 / "model_index.json").write_text(_mi())
    for c in ("unet", "vae", "text_encoder"):
        _model_comp(snap3, c, blob3)
    _weightless(snap3, "scheduler")
    _weightless(snap3, "tokenizer")
    assert xf._download_result_usable(
        snap3, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True

    snap4, blob4 = _mk_snapshot(tmp_path, "diff_variant_missing_vae")
    (snap4 / "model_index.json").write_text(_mi())
    _model_comp(snap4, "unet", blob4, variant = "fp16")
    _model_comp(snap4, "text_encoder", blob4, variant = "fp16")
    _weightless(snap4, "scheduler")
    _weightless(snap4, "tokenizer")
    assert xf._download_result_usable(
        snap4, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False
    snap5, blob5 = _mk_snapshot(tmp_path, "diff_variant_mixed")
    (snap5 / "model_index.json").write_text(_mi())
    _model_comp(snap5, "unet", blob5, variant = "fp16")
    _model_comp(snap5, "vae", blob5)
    _model_comp(snap5, "text_encoder", blob5)
    _weightless(snap5, "scheduler")
    _weightless(snap5, "tokenizer")
    assert xf._download_result_usable(
        snap5, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True


def test_post_download_rejects_diffusers_component_dir_without_weight_or_config(tmp_path):
    def _mi():
        return json.dumps({
            "_class_name": "StableDiffusionPipeline",
            "unet": ["diffusers", "UNet2DConditionModel"],
            "vae": ["diffusers", "AutoencoderKL"],
            "scheduler": ["diffusers", "PNDMScheduler"],
            "tokenizer": ["transformers", "CLIPTokenizer"],
        })

    def _base(root, name, blob):
        (root / "model_index.json").write_text(_mi())
        d = root / "unet"
        d.mkdir()
        (d / "config.json").write_text("{}")
        (d / "diffusion_pytorch_model.safetensors").symlink_to(blob)
        for n in ("scheduler", "tokenizer"):
            wl = root / n
            wl.mkdir()
            (wl / f"{n}_config.json").write_text("{}")

    snap, blob = _mk_snapshot(tmp_path, "diff_comp_nested_ckpt")
    _base(snap, "unet", blob)
    ckpt = snap / "vae" / "checkpoint-500"
    ckpt.mkdir(parents = True)
    (ckpt / "diffusion_pytorch_model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False

    snap2, blob2 = _mk_snapshot(tmp_path, "diff_comp_stray")
    _base(snap2, "unet", blob2)
    (snap2 / "vae").mkdir()
    (snap2 / "vae" / "README.md").write_text("x")
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False

    snap3, blob3 = _mk_snapshot(tmp_path, "diff_comp_complete")
    _base(snap3, "unet", blob3)
    (snap3 / "vae").mkdir()
    (snap3 / "vae" / "config.json").write_text("{}")
    (snap3 / "vae" / "diffusion_pytorch_model.safetensors").symlink_to(blob3)
    assert xf._download_result_usable(
        snap3, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True


def test_post_download_rejects_diffusers_component_with_only_sidecar_weight(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "comp_sidecar_only")
    (snap / "model_index.json").write_text(json.dumps(
        {"_class_name": "P", "unet": ["diffusers", "UNet2DConditionModel"]}))
    unet = snap / "unet"
    unet.mkdir()
    (unet / "config.json").write_text("{}")
    (unet / "adapter_model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    (unet / "diffusion_pytorch_model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True


def test_post_download_diffusers_component_weight_must_be_at_component_root(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "comp_nested_only")
    (snap / "model_index.json").write_text(json.dumps(
        {"_class_name": "P", "unet": ["diffusers", "UNet2DConditionModel"]}))
    unet = snap / "unet"
    unet.mkdir()
    (unet / "config.json").write_text("{}")
    (unet / "old").mkdir()
    (unet / "old" / "diffusion_pytorch_model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    (unet / "diffusion_pytorch_model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True


def test_post_download_disabled_diffusers_component_shard_index_not_rejected(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "disabled_comp_stale_index")
    (snap / "model_index.json").write_text(json.dumps({
        "_class_name": "StableDiffusionPipeline",
        "unet": ["diffusers", "UNet2DConditionModel"],
        "safety_checker": [None, None],
    }))
    unet = snap / "unet"
    unet.mkdir()
    (unet / "config.json").write_text("{}")
    (unet / "diffusion_pytorch_model.safetensors").symlink_to(blob)
    sc = snap / "safety_checker"
    sc.mkdir()
    (sc / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True


def test_post_download_subfolder_single_weight_beats_stale_index(tmp_path):
    """transformers reads a single canonical weight before a same-format shard index."""
    snap, blob = _mk_snapshot(tmp_path, "subdir_single_beats_index")
    enc = snap / "encoder"
    enc.mkdir()
    (enc / "model.safetensors").symlink_to(blob)
    (enc / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["encoder/*"], ignore_patterns = None) is True
    snap2, blob2 = _mk_snapshot(tmp_path, "subdir_index_only")
    enc2 = snap2 / "encoder"
    enc2.mkdir()
    (enc2 / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors"}}))
    (enc2 / "model-00001-of-00002.safetensors").symlink_to(blob2)
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = ["encoder/*"], ignore_patterns = None) is False


def test_post_download_single_variant_beats_stale_variant_index(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "single_variant_beats_index")
    (snap / "config.json").write_text("{}")
    (snap / "model.fp16.safetensors").symlink_to(blob)
    (snap / "model.safetensors.index.fp16.json").write_text(json.dumps(
        {"weight_map": {"a": "model.fp16-00001-of-00002.safetensors",
                        "b": "model.fp16-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True
    snapb, blobb = _mk_snapshot(tmp_path, "single_bin_variant_beats_index")
    (snapb / "config.json").write_text("{}")
    (snapb / "pytorch_model.fp16.bin").symlink_to(blobb)
    (snapb / "pytorch_model.bin.index.fp16.json").write_text(json.dumps(
        {"weight_map": {"a": "pytorch_model.fp16-00001-of-00002.bin"}}))
    assert xf._download_result_usable(
        snapb, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True
    snap2, _ = _mk_snapshot(tmp_path, "stale_variant_index_only")
    (snap2 / "config.json").write_text("{}")
    (snap2 / "model.safetensors.index.fp16.json").write_text(json.dumps(
        {"weight_map": {"a": "model.fp16-00001-of-00002.safetensors",
                        "b": "model.fp16-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False


def test_post_download_variant_component_sidecar_is_not_warm(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "variant_comp_sidecar_only")
    (snap / "model_index.json").write_text(json.dumps(
        {"_class_name": "P", "unet": ["diffusers", "UNet2DConditionModel"]}))
    unet = snap / "unet"
    unet.mkdir()
    (unet / "config.json").write_text("{}")
    (unet / "adapter_model.fp16.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False
    (unet / "diffusion_pytorch_model.fp16.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True


def test_post_download_diffusers_component_single_beats_stale_index(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "diff_comp_single_beats_index")
    (snap / "model_index.json").write_text(json.dumps(
        {"_class_name": "P", "unet": ["diffusers", "UNet2DConditionModel"]}))
    unet = snap / "unet"
    unet.mkdir()
    (unet / "config.json").write_text("{}")
    (unet / "diffusion_pytorch_model.safetensors").symlink_to(blob)
    (unet / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "diffusion_pytorch_model-00001-of-00002.safetensors",
                        "b": "diffusion_pytorch_model-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True
    snap2, blob2 = _mk_snapshot(tmp_path, "diff_comp_index_only")
    (snap2 / "model_index.json").write_text(json.dumps(
        {"_class_name": "P", "unet": ["diffusers", "UNet2DConditionModel"]}))
    unet2 = snap2 / "unet"
    unet2.mkdir()
    (unet2 / "config.json").write_text("{}")
    (unet2 / "diffusion_pytorch_model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "diffusion_pytorch_model-00001-of-00002.safetensors",
                        "b": "diffusion_pytorch_model-00002-of-00002.safetensors"}}))
    (unet2 / "diffusion_pytorch_model-00001-of-00002.safetensors").symlink_to(blob2)
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False


def test_post_download_adapter_single_beats_stale_index(tmp_path):
    """PEFT reads a single adapter_model.safetensors before a shard index."""
    snap, blob = _mk_snapshot(tmp_path, "adapter_single_beats_index")
    (snap / "adapter_config.json").write_text("{}")
    (snap / "adapter_model.safetensors").symlink_to(blob)
    (snap / "adapter_model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "adapter_model-00001-of-00002.safetensors",
                        "b": "adapter_model-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["adapter_model*", "adapter_config.json"],
        ignore_patterns = None) is True
    snap2, blob2 = _mk_snapshot(tmp_path, "adapter_sharded_incomplete")
    (snap2 / "adapter_config.json").write_text("{}")
    (snap2 / "adapter_model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "adapter_model-00001-of-00002.safetensors",
                        "b": "adapter_model-00002-of-00002.safetensors"}}))
    (snap2 / "adapter_model-00001-of-00002.safetensors").symlink_to(blob2)
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = ["adapter_model*", "adapter_config.json"],
        ignore_patterns = None) is False


def test_post_download_model_component_stray_sidecar_rejected(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "model_comp_stray_sidecar")
    (snap / "model_index.json").write_text(json.dumps({
        "_class_name": "StableDiffusionPipeline",
        "unet": ["diffusers", "UNet2DConditionModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "scheduler": ["diffusers", "PNDMScheduler"],
    }))
    vae = snap / "vae"; vae.mkdir()
    (vae / "config.json").write_text("{}")
    (vae / "diffusion_pytorch_model.safetensors").symlink_to(blob)
    sched = snap / "scheduler"; sched.mkdir()
    (sched / "scheduler_config.json").write_text("{}")
    unet = snap / "unet"; unet.mkdir()
    (unet / "tokenizer_config.json").write_text("{}")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    (unet / "config.json").write_text("{}")
    (unet / "diffusion_pytorch_model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True


def test_http_prep_empty_owned_set_scopes_to_nothing(tmp_path):
    """An empty owned-set purges nothing, so the stall path must pass None when ownership is empty."""
    repo = "ztest/empty-owned"
    repo_dir = tmp_path / f"models--{repo.replace('/', '--')}"
    blobs = repo_dir / "blobs"
    snap = repo_dir / "snapshots" / "sha"
    blobs.mkdir(parents = True)
    snap.mkdir(parents = True)
    old = time.time() - 600

    def _seed():
        for p in list(snap.iterdir()):
            p.unlink()
        stale_blob = blobs / "stalehash.incomplete"
        stale_blob.write_bytes(b"x")
        os.utime(stale_blob, (old, old))
        (snap / "stale.safetensors").symlink_to(blobs / "stalehash")
        return stale_blob

    stale_blob = _seed()
    _REAL_DEFAULT_PREPARE("model", repo, cache_dir = str(tmp_path), active_grace = 180,
                          owned_incomplete_blobs = set())
    assert stale_blob.exists(), "empty owned-set must scope to nothing (delete nothing)"
    assert (snap / "stale.safetensors").is_symlink()

    stale_blob = _seed()
    _REAL_DEFAULT_PREPARE("model", repo, cache_dir = str(tmp_path), active_grace = 180,
                          owned_incomplete_blobs = None)
    assert not stale_blob.exists(), "unscoped prep must purge the aged stale partial"
    assert not (snap / "stale.safetensors").is_symlink()


def test_post_download_diffusers_skips_root_model_shard_checks(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "diffusers_stale_root_index_plain")
    (snap / "model_index.json").write_text(json.dumps(
        {"_class_name": "P", "unet": ["diffusers", "U"], "vae": ["diffusers", "V"]}))
    for comp in ("unet", "vae"):
        (snap / comp).mkdir()
        (snap / comp / "diffusion_pytorch_model.safetensors").symlink_to(blob)
    (snap / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True
    snapv, blobv = _mk_snapshot(tmp_path, "diffusers_stale_root_index_variant")
    (snapv / "model_index.json").write_text(json.dumps(
        {"_class_name": "P", "unet": ["diffusers", "U"], "vae": ["diffusers", "V"]}))
    for comp in ("unet", "vae"):
        (snapv / comp).mkdir()
        (snapv / comp / "diffusion_pytorch_model.fp16.safetensors").symlink_to(blobv)
    (snapv / "model.safetensors.index.fp16.json").write_text(json.dumps(
        {"weight_map": {"a": "model.fp16-00001-of-00002.safetensors",
                        "b": "model.fp16-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snapv, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True
    (snapv / "unet" / "diffusion_pytorch_model.fp16.safetensors").unlink()
    (snapv / "unet" / "diffusion_pytorch_model.fp16-00001-of-00002.safetensors").symlink_to(blobv)
    (snapv / "unet" / "diffusion_pytorch_model.safetensors.index.fp16.json").write_text(json.dumps(
        {"weight_map": {"a": "diffusion_pytorch_model.fp16-00001-of-00002.safetensors",
                        "b": "diffusion_pytorch_model.fp16-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snapv, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False


def test_post_download_out_of_scope_malformed_index_not_rejected(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "malformed_out_of_scope")
    (snap / "config.json").write_text("{}")
    (snap / "model.safetensors").symlink_to(blob)
    (snap / "adapter_model.safetensors.index.json").write_text("{ not valid json")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["model*"], ignore_patterns = None) is True
    snap2, blob2 = _mk_snapshot(tmp_path, "malformed_in_scope")
    (snap2 / "config.json").write_text("{}")
    (snap2 / "adapter_config.json").write_text("{}")
    (snap2 / "adapter_model-00001-of-00002.safetensors").symlink_to(blob2)
    (snap2 / "adapter_model.safetensors.index.json").write_text("{ not valid json")
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = ["adapter_model*", "adapter_config.json"],
        ignore_patterns = None) is False


def test_selected_readable_weight_complete_entry_point(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "srwc_ok")
    (snap / "model.safetensors").symlink_to(blob)
    assert xf._selected_readable_weight_complete(
        snap, allow_patterns = None, ignore_patterns = None, variant = None) is True
    snap2, blob2 = _mk_snapshot(tmp_path, "srwc_ignored")
    (snap2 / "pytorch_model.bin").symlink_to(blob2)
    assert xf._selected_readable_weight_complete(
        snap2, allow_patterns = None, ignore_patterns = ["*.bin"], variant = None) is False
    snap3, blob3 = _mk_snapshot(tmp_path, "srwc_incomplete")
    (snap3 / "model-00001-of-00002.safetensors").symlink_to(blob3)
    (snap3 / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors"}}))
    assert xf._selected_readable_weight_complete(
        snap3, allow_patterns = None, ignore_patterns = None, variant = None) is False


def test_post_download_accepts_dataset_without_weight(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "ds")
    (snap / "data.parquet").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "dataset", allow_patterns = None, ignore_patterns = None) is True


def test_post_download_accepts_either_format_single_present(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "either")
    (snap / "model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model",
        allow_patterns = ["pytorch_model.bin", "model.safetensors"], ignore_patterns = None) is True


def test_pre_download_skips_intact_tokenizer_only(tmp_path):
    snap, _ = _mk_snapshot(tmp_path, "tok")
    (snap / "tokenizer.json").write_text("{}")
    (snap / "config.json").write_text("{}")
    assert xf._cache_can_skip_download(
        snap, repo_type = "model",
        allow_patterns = ["tokenizer.json", "config.json"], ignore_patterns = None) is True


def test_pre_download_partial_ignore_does_not_skip_config_only(tmp_path):
    snap, _ = _mk_snapshot(tmp_path, "cfgign")
    (snap / "config.json").write_text("{}")
    assert xf._cache_can_skip_download(
        snap, repo_type = "model", allow_patterns = None,
        ignore_patterns = ["*.safetensors", "*.bin"]) is False


def test_gate_rejects_malformed_shard_index(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "malidx")
    (snap / "model-00001-of-00002.safetensors").symlink_to(blob)
    (snap / "model.safetensors.index.json").write_text("{not valid json")
    assert hcs.snapshot_dir_is_complete(snap) is False
    snap2, blob2 = _mk_snapshot(tmp_path, "emptyidx")
    (snap2 / "model-00001-of-00002.safetensors").symlink_to(blob2)
    (snap2 / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {}}))
    assert hcs.snapshot_dir_is_complete(snap2) is False
    snap3, blob3 = _mk_snapshot(tmp_path, "listidx")
    (snap3 / "model.safetensors.index.json").write_text(json.dumps({"weight_map": ["a", "b"]}))
    assert hcs._weight_shard_index_complete(snap3 / "model.safetensors.index.json") is False


def test_shard_index_rejects_unsafe_path_refs(tmp_path):
    """Shard values are attacker-influenced, so ``base / shard`` must not probe outside the snapshot."""
    for bad in ["/etc/passwd", r"C:\evil.safetensors", "C:evil.safetensors", r"\\srv\share\x",
                "../../x.safetensors", r"..\x.safetensors", "a/../../b"]:
        assert hcs._is_unsafe_shard_ref(bad) is True, bad
    for ok in ["model-00001-of-00002.safetensors", "unet/diffusion_pytorch_model.safetensors",
               "model.fp16.safetensors"]:
        assert hcs._is_unsafe_shard_ref(ok) is False, ok
    snap, blob = _mk_snapshot(tmp_path, "unsafe_shard_idx")
    (snap / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": r"C:\Windows\System32\x.safetensors",
                        "b": "model-00002-of-00002.safetensors"}}))
    assert hcs._weight_shard_index_complete(snap / "model.safetensors.index.json") is False
    assert hcs._index_shard_rel_paths(snap / "model.safetensors.index.json", "") is None
    snap2, blob2 = _mk_snapshot(tmp_path, "safe_shard_idx")
    (snap2 / "model-00001-of-00002.safetensors").symlink_to(blob2)
    (snap2 / "model-00002-of-00002.safetensors").symlink_to(blob2)
    (snap2 / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {"a": "model-00001-of-00002.safetensors",
                        "b": "model-00002-of-00002.safetensors"}}))
    assert hcs._weight_shard_index_complete(snap2 / "model.safetensors.index.json") is True
    assert set(hcs._index_shard_rel_paths(snap2 / "model.safetensors.index.json", "")) == {
        "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}


def test_malformed_index_scope_honors_ignored_format(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "malformed_ignored_bin_idx")
    (snap / "unet").mkdir()
    (snap / "unet" / "config.json").write_text("{}")
    (snap / "unet" / "diffusion_pytorch_model.safetensors").symlink_to(blob)
    (snap / "unet" / "diffusion_pytorch_model.bin.index.json").write_text("{ truncated")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["unet/*"], ignore_patterns = ["*.bin"]) is True
    snap2, _ = _mk_snapshot(tmp_path, "malformed_read_st_idx")
    (snap2 / "unet").mkdir()
    (snap2 / "unet" / "config.json").write_text("{}")
    (snap2 / "unet" / "diffusion_pytorch_model.safetensors.index.json").write_text("{ truncated")
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = ["unet/*"], ignore_patterns = None) is False
    snap3, blob3 = _mk_snapshot(tmp_path, "malformed_diffusers_bin_idx")
    (snap3 / "model_index.json").write_text(json.dumps(
        {"_class_name": "P", "unet": ["diffusers", "U"], "vae": ["diffusers", "V"]}))
    for comp in ("unet", "vae"):
        (snap3 / comp).mkdir()
        (snap3 / comp / "diffusion_pytorch_model.safetensors").symlink_to(blob3)
    (snap3 / "unet" / "diffusion_pytorch_model.bin.index.json").write_text("{ truncated")
    assert xf._download_result_usable(
        snap3, repo_type = "model", allow_patterns = None, ignore_patterns = ["*.bin"]) is True


def test_gate_ignored_canonical_weight_does_not_prove_complete(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "ignbin")
    (snap / "config.json").write_text("{}")
    (snap / "pytorch_model.bin").symlink_to(blob)
    assert hcs.snapshot_dir_is_complete(snap, ignore_patterns = ["*.bin"]) is False
    assert hcs.snapshot_dir_is_complete(snap) is True
    # The format probe catches the .bin index's .json sidecar.
    snap2, blob2 = _mk_snapshot(tmp_path, "ignbinshard")
    (snap2 / "pytorch_model-00001-of-00001.bin").symlink_to(blob2)
    (snap2 / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {"a": "pytorch_model-00001-of-00001.bin"}}))
    assert hcs.snapshot_dir_is_complete(snap2, ignore_patterns = ["*.bin"]) is False
    assert hcs.snapshot_dir_is_complete(snap2) is True
    snap3, blob3 = _mk_snapshot(tmp_path, "stignbin")
    (snap3 / "config.json").write_text("{}")
    (snap3 / "model.safetensors").symlink_to(blob3)
    assert hcs.snapshot_dir_is_complete(snap3, ignore_patterns = ["*.bin"]) is True


def test_post_download_accepts_weightless_patterned_result(tmp_path):
    snap, _ = _mk_snapshot(tmp_path, "tokglob")
    (snap / "tokenizer.json").write_text("{}")
    (snap / "tokenizer_config.json").write_text("{}")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["tokenizer*"], ignore_patterns = None) is True
    cfg, _ = _mk_snapshot(tmp_path, "cfgonly")
    (cfg / "config.json").write_text("{}")
    assert xf._download_result_usable(
        cfg, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False


def test_gate_rejects_variant_only_shard_index(tmp_path):
    """snapshot_dir_is_complete is variant-blind."""
    snap, blob = _mk_snapshot(tmp_path, "variant")
    (snap / "config.json").write_text("{}")
    (snap / "model-00001-of-00001.fp16.safetensors").symlink_to(blob)
    (snap / "model.safetensors.index.fp16.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00001.fp16.safetensors"}}))
    assert hcs.snapshot_dir_is_complete(snap) is False
    (snap / "model-00001-of-00001.safetensors").symlink_to(blob)
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00001.safetensors"}}))
    assert hcs.snapshot_dir_is_complete(snap) is True


def test_generic_hub_http_error_type_preserved_but_status_drives_retry():
    assert "HfHubHTTPError" not in xf._DETERMINISTIC_ERROR_NAMES
    cls = xf._resolve_exception_class("HfHubHTTPError")
    assert cls is not None and issubclass(cls, BaseException)

    class _Resp:
        def __init__(self, code): self.status_code = code
    e503 = xf._instantiate_preserving_type(cls, "HfHubHTTPError: 503 service unavailable")
    e503.response = _Resp(503)
    assert xf._is_retryable_download_error(e503, on_xet = True) is True
    e403 = xf._instantiate_preserving_type(cls, "HfHubHTTPError: 403 forbidden")
    e403.response = _Resp(403)
    assert xf._is_retryable_download_error(e403, on_xet = True) is False


def test_hfvalidationerror_type_preserved_across_spawn():
    assert "HFValidationError" in xf._DETERMINISTIC_ERROR_NAMES
    cls = xf._resolve_exception_class("HFValidationError")
    assert cls is not None and issubclass(cls, BaseException)
    inst = xf._instantiate_preserving_type(cls, "HFValidationError: bad repo id")
    assert type(inst).__name__ == "HFValidationError"
    assert xf._is_retryable_download_error(inst, on_xet = True) is False


def test_oserror_subclass_type_preserved_across_spawn():
    for name in ("PermissionError", "FileNotFoundError", "IsADirectoryError", "NotADirectoryError"):
        cls = xf._resolve_exception_class(name)
        assert cls is not None and issubclass(cls, OSError) and cls.__name__ == name
    perm = xf._instantiate_preserving_type(xf._resolve_exception_class("PermissionError"), "denied")
    assert isinstance(perm, PermissionError)
    assert xf._is_retryable_download_error(perm, on_xet = True) is False
    assert xf._resolve_exception_class("ValueError") is None


def test_weight_pattern_selector_handles_globs(tmp_path):
    weightless = ["tokenizer*", "*.json", "config.json", "tokenizer.model", "*.txt"]
    weighty = [
        "model.safetensors", "*.safetensors", "model.?afetensors", "model.[sp]afetensors",
        "checkpoint-*/model.?afetensors", "unet/*", "adapter_model*", "consolidated*", "model.gguf",
    ]
    for pat in weightless:
        assert hcs.request_can_include_weights([pat], None) is False, pat
    for pat in weighty:
        assert hcs.request_can_include_weights([pat], None) is True, pat


def test_post_download_rejects_config_only_for_explicit_weight_pattern(tmp_path):
    snap, _ = _mk_snapshot(tmp_path, "patcfg")
    (snap / "config.json").write_text("{}")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["model.safetensors"], ignore_patterns = None) is False
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["adapter_model.safetensors"],
        ignore_patterns = None) is False


def test_post_download_rejects_incomplete_canonical_root_shards(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "incshard")
    (snap / "config.json").write_text("{}")
    (snap / "model-00001-of-00002.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    (snap / "model-00002-of-00002.safetensors").symlink_to(blob)
    (snap / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors",
                                   "b": "model-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True
    vsnap, vblob = _mk_snapshot(tmp_path, "vshard")
    (vsnap / "config.json").write_text("{}")
    (vsnap / "model-00001-of-00001.fp16.safetensors").symlink_to(vblob)
    assert xf._download_result_usable(
        vsnap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False


def test_local_token_not_found_error_type_preserved():
    assert "LocalTokenNotFoundError" in xf._DETERMINISTIC_ERROR_NAMES
    cls = xf._resolve_exception_class("LocalTokenNotFoundError")
    assert cls is not None and issubclass(cls, BaseException)
    assert xf._is_retryable_download_error(
        xf._instantiate_preserving_type(cls, "LocalTokenNotFoundError: token required"),
        on_xet = True) is False


def test_metadata_directory_pattern_is_weightless(tmp_path):
    assert hcs.request_can_include_weights(["tokenizer/"], None) is False
    assert hcs.request_can_include_weights(["processor/"], None) is False
    assert hcs.request_can_include_weights(["unet/"], None) is True
    assert hcs.request_can_include_weights(["checkpoint-10/"], None) is True
    snap, _ = _mk_snapshot(tmp_path, "tokdir")
    (snap / "tokenizer").mkdir()
    (snap / "tokenizer" / "tokenizer.json").write_text("{}")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["tokenizer/"], ignore_patterns = None) is True


def test_metadata_directory_glob_is_weightless(tmp_path):
    assert hcs.request_can_include_weights(["tokenizer/*"], None) is False
    assert hcs.request_can_include_weights(["tokenizer/*.json"], None) is False
    assert hcs.request_can_include_weights(["processor/*"], None) is False
    assert hcs.request_can_include_weights(["unet/*"], None) is True
    assert hcs.request_can_include_weights(["checkpoint-10/*"], None) is True
    snap, _ = _mk_snapshot(tmp_path, "tokglob")
    (snap / "tokenizer").mkdir()
    (snap / "tokenizer" / "tokenizer.json").write_text("{}")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["tokenizer/*"], ignore_patterns = None) is True


def test_allow_star_with_all_weights_ignored_is_weightless(tmp_path):
    all_weight_ignores = [
        "*.safetensors", "*.bin", "*.pt", "*.pth", "*.gguf",
        "*.ckpt", "*.onnx", "*.msgpack", "*.h5", "*.pdparams",
    ]
    assert hcs.request_can_include_weights(["*"], all_weight_ignores) is False
    assert hcs.request_can_include_weights(["*"], None) is True
    assert hcs.request_can_include_weights(["unet/*"], all_weight_ignores) is False
    assert hcs.request_can_include_weights(["unet/*"], ["*.bin"]) is True
    assert hcs.request_can_include_weights(["*.safetensors"], ["*.bin"]) is True
    snap, _ = _mk_snapshot(tmp_path, "cfgonly")
    (snap / "config.json").write_text("{}")
    (snap / "tokenizer.json").write_text("{}")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["*"], ignore_patterns = all_weight_ignores) is True


def test_post_download_rejects_checkpoint_only_root_model(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "ckonly")
    (snap / "config.json").write_text("{}")
    (snap / "checkpoint-7").mkdir()
    (snap / "checkpoint-7" / "model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["checkpoint-7/*"], ignore_patterns = None) is True
    # model_index.json is what lets diffusers subfolder weights count.
    dsnap, dblob = _mk_snapshot(tmp_path, "diff")
    (dsnap / "model_index.json").write_text("{}")
    (dsnap / "unet").mkdir()
    (dsnap / "unet" / "diffusion_pytorch_model.safetensors").symlink_to(dblob)
    assert xf._download_result_usable(
        dsnap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True
    dck, dckb = _mk_snapshot(tmp_path, "diff_ckpt")
    (dck / "model_index.json").write_text("{}")
    (dck / "checkpoint-7").mkdir()
    (dck / "checkpoint-7" / "diffusion_pytorch_model.safetensors").symlink_to(dckb)
    assert xf._download_result_usable(
        dck, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False


def test_post_download_rejects_adapter_only_for_default_load(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "adapter_only_default")
    (snap / "adapter_model.safetensors").symlink_to(blob)
    (snap / "adapter_config.json").write_text("{}")
    (snap / "config.json").write_text("{}")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["adapter_model*", "adapter_config.json"],
        ignore_patterns = None) is True
    (snap / "model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True


def test_post_download_variant_root_check_ignores_adapter_index(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "var_adapter_idx")
    (snap / "model.fp16.safetensors").symlink_to(blob)
    (snap / "adapter_model.safetensors.index.fp16.json").write_text(json.dumps(
        {"weight_map": {"a": "adapter_model.fp16-00001-of-00002.safetensors",
                        "b": "adapter_model.fp16-00002-of-00002.safetensors"}}))
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True
    snap2, blob2 = _mk_snapshot(tmp_path, "var_root_idx_incomplete")
    (snap2 / "model.safetensors.index.fp16.json").write_text(json.dumps(
        {"weight_map": {"a": "model.fp16-00001-of-00002.safetensors",
                        "b": "model.fp16-00002-of-00002.safetensors"}}))
    (snap2 / "model.fp16-00001-of-00002.safetensors").symlink_to(blob2)
    assert xf._download_result_usable(
        snap2, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False


def test_post_download_rejects_variant_only_root_for_default_load(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "var_only")
    (snap / "model.fp16.safetensors").symlink_to(blob)
    (snap / "config.json").write_text("{}")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    snap_sh, blob_sh = _mk_snapshot(tmp_path, "var_only_sharded")
    (snap_sh / "model.fp16-00001-of-00002.safetensors").symlink_to(blob_sh)
    (snap_sh / "config.json").write_text("{}")
    assert xf._download_result_usable(
        snap_sh, repo_type = "model", allow_patterns = None, ignore_patterns = None) is False
    (snap / "model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = None, ignore_patterns = None) is True
    assert xf._download_result_usable(
        snap_sh, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is False  # sharded variant with no index is still incomplete
    snap_v, blob_v = _mk_snapshot(tmp_path, "var_single")
    (snap_v / "model.fp16.safetensors").symlink_to(blob_v)
    (snap_v / "config.json").write_text("{}")
    assert xf._download_result_usable(
        snap_v, repo_type = "model", allow_patterns = None, ignore_patterns = None,
        variant = "fp16") is True


def test_post_download_variant_either_format_exact_alternatives(tmp_path):
    snap, blob = _mk_snapshot(tmp_path, "var_either")
    (snap / "model.fp16.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        snap, repo_type = "model",
        allow_patterns = ["model.fp16.safetensors", "pytorch_model.fp16.bin"],
        ignore_patterns = None, variant = "fp16") is True
    snap_c, blob_c = _mk_snapshot(tmp_path, "canon_either")
    (snap_c / "pytorch_model.bin").symlink_to(blob_c)
    assert xf._download_result_usable(
        snap_c, repo_type = "model",
        allow_patterns = ["model.safetensors", "pytorch_model.bin"], ignore_patterns = None) is True
    snap_d, blob_d = _mk_snapshot(tmp_path, "base_and_adapter")
    (snap_d / "adapter_model.safetensors").symlink_to(blob_d)
    assert xf._download_result_usable(
        snap_d, repo_type = "model",
        allow_patterns = ["model.safetensors", "adapter_model.safetensors"],
        ignore_patterns = None) is False


def test_post_download_validates_weightless_named_subset(tmp_path):
    snap, _ = _mk_snapshot(tmp_path, "noname")
    (snap / "config.json").write_text("{}")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["tokenizer.json"], ignore_patterns = None) is False
    assert xf._download_result_usable(
        snap, repo_type = "dataset", allow_patterns = ["data.parquet"], ignore_patterns = None) is False
    (snap / "tokenizer.json").write_text("{}")
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["tokenizer.json"], ignore_patterns = None) is True
    assert xf._download_result_usable(
        snap, repo_type = "model", allow_patterns = ["*.json"], ignore_patterns = None) is True


def test_post_download_rejects_missing_exact_weight_request(tmp_path):
    base, blob = _mk_snapshot(tmp_path, "baseonly")
    (base / "model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        base, repo_type = "model", allow_patterns = ["adapter_model.safetensors"],
        ignore_patterns = None) is False
    assert xf._download_result_usable(
        base, repo_type = "model",
        allow_patterns = ["model.safetensors", "adapter_model.safetensors"], ignore_patterns = None) is False
    assert xf._download_result_usable(
        base, repo_type = "model",
        allow_patterns = ["model.safetensors", "pytorch_model.bin"], ignore_patterns = None) is True
    (base / "adapter_model.safetensors").symlink_to(blob)
    assert xf._download_result_usable(
        base, repo_type = "model",
        allow_patterns = ["model.safetensors", "adapter_model.safetensors"], ignore_patterns = None) is True


def test_dataset_unpatterned_or_glob_partial_does_not_skip_child(tmp_path):
    snap, _ = _mk_snapshot(tmp_path, "dspart")
    (snap / "README.md").write_text("partial")
    assert xf._cache_can_skip_download(
        snap, repo_type = "dataset", allow_patterns = None, ignore_patterns = None) is False
    assert xf._cache_can_skip_download(
        snap, repo_type = "dataset", allow_patterns = ["*.parquet"], ignore_patterns = None) is False
    assert xf._cache_can_skip_download(
        snap, repo_type = "dataset", allow_patterns = ["README.md"], ignore_patterns = None) is True


def test_http_prep_scopes_blob_cleanup_to_owned_partials(tmp_path):
    repo = "ztest/concurrent-blobs"
    repo_dir = tmp_path / f"models--{repo.replace('/', '--')}"
    blobs = repo_dir / "blobs"
    snap = repo_dir / "snapshots" / "sha"
    blobs.mkdir(parents = True)
    snap.mkdir(parents = True)
    old = time.time() - 600

    def _seed():
        owned = blobs / "ownedhash.incomplete"
        sibling = blobs / "siblinghash.incomplete"
        owned.write_bytes(b"o")
        sibling.write_bytes(b"s")
        os.utime(owned, (old, old))
        os.utime(sibling, (old, old))
        for name in list(snap.iterdir()):
            name.unlink()
        (snap / "our.safetensors").symlink_to(blobs / "ownedhash")
        (snap / "sib.safetensors").symlink_to(blobs / "siblinghash")
        return owned, sibling

    owned, sibling = _seed()
    _REAL_DEFAULT_PREPARE(
        "model", repo, cache_dir = str(tmp_path), active_grace = 180,
        owned_incomplete_blobs = {"ownedhash.incomplete"})
    assert not owned.exists(), "our own stalled partial must be purged"
    assert sibling.exists(), "a concurrent sibling's partial must be spared"
    assert not (snap / "our.safetensors").is_symlink()
    assert (snap / "sib.safetensors").is_symlink(), "sibling's dangling link must be spared"

    owned, sibling = _seed()
    _REAL_DEFAULT_PREPARE(
        "model", repo, cache_dir = str(tmp_path), active_grace = 180, owned_incomplete_blobs = None)
    assert not owned.exists() and not sibling.exists()


def test_connect_phase_hang_is_detected(hf_cache):
    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 5.0, connect_timeout = 0.3,
        # A download child to kill, so the connect clock applies.
        watch_connect = True,
    )
    try:
        assert _wait(lambda: len(calls) >= 1, timeout = 3.0), \
            "watchdog never fired on a child that produced no data at all"
    finally:
        stop.set()
    assert "did not start" in calls[0].lower()


def test_connect_grace_is_longer_than_the_stall_trip():
    assert xf.DEFAULT_CONNECT_TIMEOUT > xf.DEFAULT_STALL_TIMEOUT
    assert xf.DEFAULT_STALL_TIMEOUT == 30.0
    assert xf.DEFAULT_HTTP_STALL_TIMEOUT > xf.DEFAULT_STALL_TIMEOUT


@pytest.mark.parametrize(
    "xet_disabled, expected",
    [(False, xf.DEFAULT_STALL_TIMEOUT), (True, xf.DEFAULT_HTTP_STALL_TIMEOUT)],
)
def test_default_stall_timeout_is_transport_aware(hf_cache, monkeypatch, xet_disabled, expected):
    defaults: dict[str, float] = {}

    def _record(name, default):
        defaults[name] = default
        return default

    monkeypatch.setattr(xf, "_env_seconds", _record)
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = lambda _m: None, xet_disabled = xet_disabled,
    )
    stop.set()
    assert defaults["UNSLOTH_XET_STALL_TIMEOUT"] == expected
    assert defaults["UNSLOTH_XET_CONNECT_TIMEOUT"] == xf.DEFAULT_CONNECT_TIMEOUT


def test_stall_timeout_env_override(monkeypatch):
    monkeypatch.setenv("UNSLOTH_XET_STALL_TIMEOUT", "7.5")
    assert xf._env_seconds("UNSLOTH_XET_STALL_TIMEOUT", 30.0) == 7.5


@pytest.mark.parametrize("bad", ["abc", "-1", "0", ""])
def test_stall_timeout_env_ignores_junk(monkeypatch, bad):
    monkeypatch.setenv("UNSLOTH_XET_STALL_TIMEOUT", bad)
    assert xf._env_seconds("UNSLOTH_XET_STALL_TIMEOUT", 30.0) == 30.0


def test_post_download_init_is_not_a_stall(hf_cache):
    blobs = _blobs_dir(hf_cache)
    part = blobs / "finishing.incomplete"
    part.write_bytes(b"\0" * 1024)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 5.0, connect_timeout = 5.0,
    )
    try:
        # Long hold so a loaded suite's watchdog thread still sees the partial before the unlink.
        time.sleep(0.6)
        part.unlink()
        (blobs / "finishing").write_bytes(b"\0" * 1024)
        time.sleep(1.0)                    # inside both budgets: finishing up is not a hang
        assert calls == [], "watchdog fired during post-download initialisation"
    finally:
        stop.set()


def test_lock_wait_behind_a_live_peer_is_not_a_stall(hf_cache):
    blobs = _blobs_dir(hf_cache)
    peer = blobs / "held-by-the-other-writer.incomplete"
    peer.write_bytes(b"\0" * 1024)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 5.0, connect_timeout = 0.3,
        watch_new_partials_only = True,
        baseline_incomplete_blobs = {peer.name},
        child_pid = None,
    )
    try:
        for _ in range(20):
            peer.write_bytes(peer.read_bytes() + b"\0" * 4096)
            time.sleep(0.05)
        assert calls == [], f"watchdog killed a legitimate cache-lock wait: {calls}"
    finally:
        stop.set()


def test_connect_timeout_still_trips_when_nothing_is_moving(hf_cache):
    _blobs_dir(hf_cache)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 5.0, connect_timeout = 0.3,
        watch_new_partials_only = True,
        child_pid = None,
        # A download child to kill, so the connect clock applies.
        watch_connect = True,
    )
    try:
        assert _wait(lambda: bool(calls), timeout = 3.0), "connect timeout never fired"
        assert "did not start" in calls[0]
    finally:
        stop.set()


def test_empty_partial_gets_the_connect_deadline_not_the_stall_one(hf_cache):
    blobs = _blobs_dir(hf_cache)
    (blobs / "opened-but-empty.incomplete").write_bytes(b"")

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 0.3, connect_timeout = 30.0,
    )
    try:
        time.sleep(1.0)
        assert calls == [], f"empty partial was charged the data deadline: {calls}"
    finally:
        stop.set()


def test_a_partial_that_stops_growing_still_trips(hf_cache):
    blobs = _blobs_dir(hf_cache)
    part = blobs / "growing-then-frozen.incomplete"
    part.write_bytes(b"\0" * 4096)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 0.4, connect_timeout = 30.0,
    )
    try:
        part.write_bytes(b"\0" * 8192)
        assert _wait(lambda: bool(calls), timeout = 3.0), "frozen partial never tripped"
        assert "no progress" in calls[0]
    finally:
        stop.set()


def test_owned_partial_is_purged_even_when_freshly_killed(hf_cache):
    blobs = _blobs_dir(hf_cache)
    mine = blobs / "killed-child.incomplete"
    theirs = blobs / "live-sibling.incomplete"
    for f in (mine, theirs):
        f.write_bytes(b"\0" * 1024)

    _REAL_DEFAULT_PREPARE(
        "model", REPO, cache_dir = str(hf_cache),
        active_grace = 180.0,
        owned_incomplete_blobs = {mine.name},
    )

    assert not mine.exists(), "the stalled child's own partial survived the purge"
    assert theirs.exists(), "a live sibling's partial was deleted"


def test_cached_blobs_do_not_consume_the_connect_budget(hf_cache):
    """Repo-wide bytes include already completed blobs, which must not start the data deadline."""
    blobs = _blobs_dir(hf_cache)
    (blobs / "already-complete-config").write_bytes(b"\0" * 65536)  # no .incomplete suffix
    (blobs / "opened-but-empty.incomplete").write_bytes(b"")

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 0.3, connect_timeout = 30.0,
    )
    try:
        time.sleep(1.0)
        assert calls == [], f"a cached blob was read as progress on the current file: {calls}"
    finally:
        stop.set()


def test_a_child_buffering_from_the_network_is_not_a_stall(hf_cache, monkeypatch):
    """RSS is the sensor: rchar stays flat because reqwest reads sockets with recv(2)."""
    blobs = _blobs_dir(hf_cache)
    (blobs / "buffering.incomplete").write_bytes(b"\0" * 4096)

    rss = {"v": 100 * 1024 * 1024}

    def _growing_rss(_pid):
        rss["v"] += 12 * 1024 * 1024   # ~one 5s tick of a 20 Mbit link
        return rss["v"]

    monkeypatch.setattr(xf, "_child_rss", _growing_rss)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 0.3, connect_timeout = 30.0,
        child_pid = _supervised_child(monkeypatch, "buffering.incomplete"),
    )
    try:
        time.sleep(1.2)
        assert calls == [], f"watchdog killed a child that was still receiving data: {calls}"
    finally:
        stop.set()


def test_a_child_that_stops_receiving_still_trips(hf_cache, monkeypatch):
    blobs = _blobs_dir(hf_cache)
    (blobs / "hung.incomplete").write_bytes(b"\0" * 4096)

    monkeypatch.setattr(xf, "_child_rss", lambda _pid: 100 * 1024 * 1024)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 0.3, connect_timeout = 30.0,
        child_pid = _supervised_child(monkeypatch, "hung.incomplete"),
    )
    try:
        assert _wait(lambda: bool(calls), timeout = 3.0), "a hung child never tripped"
        assert "no progress" in calls[0]
    finally:
        stop.set()


def test_the_buffering_grace_is_skipped_when_rss_is_unreadable(hf_cache, monkeypatch):
    blobs = _blobs_dir(hf_cache)
    (blobs / "hung.incomplete").write_bytes(b"\0" * 4096)

    monkeypatch.setattr(xf, "_child_rss", lambda _pid: None)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 0.3, connect_timeout = 30.0,
        child_pid = _supervised_child(monkeypatch, "hung.incomplete"),
    )
    try:
        assert _wait(lambda: bool(calls), timeout = 3.0), "unreadable RSS must not disarm the stall"
    finally:
        stop.set()


def test_snapshot_lock_waiter_is_not_killed_while_a_peer_owns_the_partial(hf_cache, monkeypatch):
    blobs = _blobs_dir(hf_cache)
    peer = blobs / "owned-by-the-writer.incomplete"
    peer.write_bytes(b"\0" * (8 * 1024 * 1024))   # peer is buffering: present, fresh, not growing

    monkeypatch.setattr(xf, "_child_open_incomplete_blobs", lambda _pid: set())
    monkeypatch.setattr(xf, "_child_rss", lambda _pid: 100 * 1024 * 1024)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 0.3, connect_timeout = 30.0,
        child_pid = 4242,
    )
    try:
        time.sleep(1.2)
        assert calls == [], f"a snapshot cache-lock waiter was killed as stalled: {calls}"
    finally:
        stop.set()


def test_snapshot_child_that_owns_a_frozen_partial_still_trips(hf_cache, monkeypatch):
    blobs = _blobs_dir(hf_cache)
    mine = blobs / "owned-by-me.incomplete"
    mine.write_bytes(b"\0" * (8 * 1024 * 1024))

    monkeypatch.setattr(xf, "_child_open_incomplete_blobs", lambda _pid: {mine.name})
    monkeypatch.setattr(xf, "_child_rss", lambda _pid: 100 * 1024 * 1024)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 0.3, connect_timeout = 30.0,
        child_pid = 4242,
    )
    try:
        assert _wait(lambda: bool(calls), timeout = 3.0), "a child owning a frozen partial never tripped"
        assert "no progress" in calls[0]
    finally:
        stop.set()


def test_a_hang_between_snapshot_files_is_detected(hf_cache):
    blobs = _blobs_dir(hf_cache)
    part = blobs / "first-file.incomplete"
    part.write_bytes(b"\0" * 1024)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 5.0, connect_timeout = 0.4,
        # A download child to kill, so the connect clock applies.
        watch_connect = True,
    )
    try:
        time.sleep(0.3)
        part.unlink()
        (blobs / "first-file").write_bytes(b"\0" * 1024)
        assert _wait(lambda: bool(calls), timeout = 4.0), "a hang between files was never detected"
        assert "did not resume" in calls[0], calls
    finally:
        stop.set()


def test_single_file_lock_waiter_survives_a_buffering_peer(hf_cache):
    """A buffering peer's partial stays flat, so disk growth alone cannot prove it is alive."""
    blobs = _blobs_dir(hf_cache)
    peer = blobs / "held-by-a-buffering-peer.incomplete"
    peer.write_bytes(b"\0" * 4096)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 5.0, connect_timeout = 0.3,
        watch_new_partials_only = True,
        baseline_incomplete_blobs = {peer.name},
        child_pid = None,
    )
    try:
        time.sleep(1.2)
        assert calls == [], f"a waiter was killed while its peer was buffering: {calls}"
    finally:
        stop.set()


def test_a_stale_peer_partial_does_not_mask_a_real_hang(hf_cache):
    import os as _os

    blobs = _blobs_dir(hf_cache)
    stale = blobs / "abandoned.incomplete"
    stale.write_bytes(b"\0" * 4096)
    old = time.time() - 10_000
    _os.utime(stale, (old, old))

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 5.0, connect_timeout = 0.3,
        watch_new_partials_only = True,
        baseline_incomplete_blobs = {stale.name},
        child_pid = None,
        # A download child to kill, so the connect clock applies.
        watch_connect = True,
    )
    try:
        assert _wait(lambda: bool(calls), timeout = 3.0), "a stale partial masked a real hang"
        assert "did not start" in calls[0]
    finally:
        stop.set()


def test_a_second_buffering_episode_after_a_drain_is_not_a_stall(hf_cache, monkeypatch):
    """xet's buffer is reused across files, so a lifetime RSS peak baseline would hide later fills."""
    blobs = _blobs_dir(hf_cache)
    part = blobs / "shard.incomplete"
    part.write_bytes(b"\0" * 4096)

    rss = {"v": 400 * 1024 * 1024}
    monkeypatch.setattr(xf, "_child_rss", lambda _pid: rss["v"])

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 0.3, connect_timeout = 30.0,
        child_pid = _supervised_child(monkeypatch, "shard.incomplete"),
    )
    try:
        time.sleep(0.15)
        part.write_bytes(b"\0" * 8192)
        rss["v"] = 90 * 1024 * 1024
        time.sleep(0.15)
        for _ in range(20):
            rss["v"] += 12 * 1024 * 1024
            time.sleep(0.05)
        assert calls == [], f"a child refilling after a drain was killed: {calls}"
    finally:
        stop.set()


def test_a_thin_link_buffering_slowly_is_not_a_stall(hf_cache, monkeypatch):
    """Do not compare consecutive RSS samples: slow links would false-trip on their first buffering episode."""
    blobs = _blobs_dir(hf_cache)
    (blobs / "slow.incomplete").write_bytes(b"\0" * 4096)

    rss = {"v": 100 * 1024 * 1024}

    def _slow(_pid):
        rss["v"] += 1_900_000            # well under _RSS_PROGRESS_EPSILON per tick
        return rss["v"]

    monkeypatch.setattr(xf, "_child_rss", _slow)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 0.6, connect_timeout = 30.0,
        child_pid = _supervised_child(monkeypatch, "slow.incomplete"),
    )
    try:
        time.sleep(1.0)
        assert calls == [], f"a slow but healthy buffering child was killed: {calls}"
    finally:
        stop.set()


def test_a_later_snapshot_file_gets_the_connect_deadline_too(hf_cache):
    blobs = _blobs_dir(hf_cache)
    first = blobs / "file-one.incomplete"
    first.write_bytes(b"\0" * 4096)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 0.3, connect_timeout = 30.0,
    )
    try:
        time.sleep(0.15)
        first.rename(blobs / "file-one")
        (blobs / "file-two.incomplete").write_bytes(b"")
        time.sleep(1.0)
        assert calls == [], f"file 2 was charged the data deadline: {calls}"
    finally:
        stop.set()


def test_a_slow_peers_partial_stays_live_past_the_http_stall_window(hf_cache, monkeypatch):
    import os as _os

    blobs = _blobs_dir(hf_cache)
    peer = blobs / "peer-owned.incomplete"
    peer.write_bytes(b"\0" * (16 * 1024 * 1024))
    old = time.time() - 200.0                 # past the old 180s window, inside the 1h ceiling
    _os.utime(peer, (old, old))

    monkeypatch.setattr(xf, "_child_open_incomplete_blobs", lambda _pid: set())
    monkeypatch.setattr(xf, "_child_rss", lambda _pid: 100 * 1024 * 1024)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 5.0, connect_timeout = 0.3,
        watch_new_partials_only = True, baseline_incomplete_blobs = {peer.name},
        child_pid = os.getpid(), watch_connect = True,
    )
    try:
        time.sleep(1.5)
        assert calls == [], f"a healthy peer on a slow link was treated as dead: {calls}"
    finally:
        stop.set()


def test_a_peer_hold_after_bytes_is_bounded_by_the_ceiling(hf_cache, monkeypatch):
    import os as _os
    import threading as _threading

    monkeypatch.setattr(xf, "PEER_SUPPRESSION_CEILING", 0.5)
    monkeypatch.setattr(xf, "_child_open_incomplete_blobs", lambda _pid: set())
    monkeypatch.setattr(xf, "_child_rss", lambda _pid: 100 * 1024 * 1024)

    blobs = _blobs_dir(hf_cache)
    peer = blobs / "peer-owned.incomplete"
    peer.write_bytes(b"\0" * (16 * 1024 * 1024))

    # Keep the peer's mtime fresh so only the hold ceiling can end the suppression.
    done = _threading.Event()

    def _keep_fresh():
        while not done.wait(0.05):
            now = time.time()
            try:
                _os.utime(peer, (now, now))
            except OSError:
                return

    toucher = _threading.Thread(target = _keep_fresh, daemon = True)
    toucher.start()

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 0.3, connect_timeout = 30.0,
        child_pid = os.getpid(),
    )
    try:
        assert _wait(lambda: bool(calls), timeout = 4.0), "a stale peer held the clock off forever"
        assert "no progress" in calls[0]
    finally:
        stop.set()
        done.set()
        toucher.join(2.0)


def test_a_link_below_the_rss_epsilon_rate_is_not_a_stall(hf_cache, monkeypatch):
    blobs = _blobs_dir(hf_cache)
    (blobs / "shard.incomplete").write_bytes(b"\0" * 4096)

    # 400 KiB per tick is over the 256 KiB noise floor and under the 4 MiB epsilon.
    rss = {"v": 100 * 1024 * 1024}
    monkeypatch.setattr(xf, "_child_rss", lambda _pid: rss["v"])
    monkeypatch.setattr(xf, "DEFAULT_HTTP_STALL_TIMEOUT", 30.0)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 0.4, connect_timeout = 30.0,
        child_pid = _supervised_child(monkeypatch, "shard.incomplete"),
    )
    try:
        for _ in range(30):
            rss["v"] += 400 * 1024
            time.sleep(0.05)
        assert calls == [], f"a slow but healthy link was killed: {calls}"
    finally:
        stop.set()


def test_a_frozen_child_still_trips_on_the_short_deadline(hf_cache, monkeypatch):
    blobs = _blobs_dir(hf_cache)
    (blobs / "shard.incomplete").write_bytes(b"\0" * 4096)

    monkeypatch.setattr(xf, "_child_rss", lambda _pid: 100 * 1024 * 1024)
    monkeypatch.setattr(xf, "DEFAULT_HTTP_STALL_TIMEOUT", 30.0)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 0.4, connect_timeout = 30.0,
        child_pid = _supervised_child(monkeypatch, "shard.incomplete"),
    )
    try:
        assert _wait(lambda: bool(calls), timeout = 3.0), "a frozen child was given the patient deadline"
        assert "no progress" in calls[0]
    finally:
        stop.set()


def test_a_whole_load_caller_is_not_charged_the_connect_clock(hf_cache):
    blobs = _blobs_dir(hf_cache)
    (blobs / "cached-weights").write_bytes(b"\0" * 4096)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 5.0, connect_timeout = 0.3,
        child_pid = None,        # no supervised downloader -> nothing to kill, nothing to time
    )
    try:
        time.sleep(1.5)
        assert calls == [], f"a cached whole-model load was reported as a stall: {calls}"
    finally:
        stop.set()


def test_an_exited_child_is_finalising_not_hung(hf_cache):
    blobs = _blobs_dir(hf_cache)
    (blobs / "done").write_bytes(b"\0" * 4096)

    dead = subprocess.Popen([sys.executable, "-c", ""])
    dead.wait()

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 5.0, connect_timeout = 0.3,
        child_pid = dead.pid, watch_connect = True,
    )
    try:
        time.sleep(1.0)
        assert calls == [], f"an exited child was reported as a stall: {calls}"
    finally:
        stop.set()


def test_peer_liveness_cannot_suppress_the_clock_forever(hf_cache, monkeypatch):
    monkeypatch.setattr(xf, "PEER_SUPPRESSION_CEILING", 0.5)
    blobs = _blobs_dir(hf_cache)
    monkeypatch.setattr(xf, "_child_open_incomplete_blobs", lambda _pid: set())
    monkeypatch.setattr(xf, "_child_rss", lambda _pid: 100 * 1024 * 1024)

    calls: list[str] = []
    stop = xf.start_watchdog(
        repo_ids = [REPO], on_stall = calls.append,
        interval = 0.05, stall_timeout = 5.0, connect_timeout = 0.3,
        watch_new_partials_only = True,
        # A live pid, because the connect clock skips an exited child.
        child_pid = os.getpid(),
        watch_connect = True,
    )
    try:
        for i in range(40):
            peer = blobs / f"unrelated-{i}.incomplete"
            peer.write_bytes(b"\0" * (1024 * (i + 1)))
            time.sleep(0.05)
            if calls:
                break
        assert calls, "an unrelated series suppressed the connect clock indefinitely"
        assert "did not start" in calls[0]
    finally:
        stop.set()


def test_a_seeded_parent_still_hands_the_child_its_own_disks_numbers(monkeypatch, tmp_path):
    import collections
    import os
    import shutil

    from unsloth_zoo import hf_xet_tuning as tuning

    GB = 1_000_000_000
    roomy = tmp_path / "roomy"
    tight = tmp_path / "tight"
    for directory in (roomy, tight):
        directory.mkdir()
    usage = collections.namedtuple("usage", "total used free")

    def _disk_usage(path):
        text = str(path)
        if text.startswith(str(tight)):
            return usage(1 * GB, 1 * GB, 0)
        if text.startswith(str(roomy)):
            return usage(9000 * GB, 1000 * GB, 8000 * GB)
        raise OSError(f"unexpected filesystem: {text}")

    monkeypatch.setattr(shutil, "disk_usage", _disk_usage)
    monkeypatch.setattr(tuning, "_psutil_memory", lambda: (2048 * GB, 2048 * GB))
    monkeypatch.setattr(tuning, "cgroup_memory_limit", lambda: None)
    for var in ("HF_XET_HIGH_PERFORMANCE", "HF_XET_HP", "UNSLOTH_XET_FORCE_CAPS"):
        monkeypatch.delenv(var, raising = False)

    # This is what import leaves behind: the default cache's numbers, recorded as ours.
    key = "HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT"
    monkeypatch.setenv("HF_HUB_CACHE", str(roomy / "hub"))
    monkeypatch.setenv(key, str(64 * GB))
    monkeypatch.setattr(tuning, "_SEEDED_INTO_ENVIRON", {key: str(64 * GB)}, raising = False)

    rec: dict = {}
    monkeypatch.setattr(xf, "_CTX", _FakeCtx(rec, {"ok": True, "path": "/cache/x"}))
    xf._run_download_attempt(
        DL_REPO, kind = "snapshot",
        params = {"repo_id": DL_REPO, "cache_dir": str(tight / "hub")}, token = None,
        repo_type = "model", disable_xet = False, cancel_event = None,
        stall_timeout = 0.2, interval = 0.05, grace_period = 0.2, on_status = None,
    )
    assert int(rec["xet"][key]) == 1 * GB
    assert os.environ[key] == str(64 * GB)


def test_a_fixed_alias_set_after_import_reaches_the_spawned_child(monkeypatch):
    from unsloth_zoo import hf_xet_tuning as tuning

    clean = {k: v for k, v in os.environ.items() if not k.startswith("HF_XET_") and k != "UNSLOTH_XET_FORCE_CAPS"}
    monkeypatch.setattr(os, "environ", clean)
    monkeypatch.setattr(tuning, "_SEEDED_INTO_ENVIRON", {})
    monkeypatch.setattr(tuning, "system_profile", lambda _cache_dir = None: tuning.SystemProfile(
        total_ram_bytes = 16 * 2**30, available_ram_bytes = 16 * 2**30, cpu_count = 8,
        ram_source = "test", cpu_source = "test", disk_source = "unknown",
    ))
    tuning.apply_xet_env()
    seeded = {k: os.environ[k] for k in tuning._AC_DOWNLOAD_KEYS}
    os.environ["HF_XET_FIXED_DOWNLOAD_CONCURRENCY"] = "128"

    rec: dict = {}
    monkeypatch.setattr(xf, "_CTX", _FakeCtx(rec, {"ok": True, "path": "/cache/x"}))
    xf._run_download_attempt(
        DL_REPO, kind = "snapshot", params = {"repo_id": DL_REPO}, token = None,
        repo_type = "model", disable_xet = False, cancel_event = None,
        stall_timeout = 0.2, interval = 0.05, grace_period = 0.2, on_status = None,
    )
    assert not set(tuning._AC_DOWNLOAD_KEYS) & set(rec["xet"])
    assert rec["xet"]["HF_XET_FIXED_DOWNLOAD_CONCURRENCY"] == "128"
    assert {k: os.environ[k] for k in tuning._AC_DOWNLOAD_KEYS} == seeded


def test_a_concurrent_spawns_overlay_is_not_read_as_the_users_own_settings(monkeypatch, tmp_path):
    import collections
    import shutil
    import threading

    from unsloth_zoo import hf_xet_tuning as tuning

    GB = 1_000_000_000
    key = "HF_XET_RECONSTRUCTION_DOWNLOAD_BUFFER_LIMIT"
    roomy = tmp_path / "roomy"
    tight = tmp_path / "tight"
    for directory in (roomy, tight):
        directory.mkdir()
    usage = collections.namedtuple("usage", "total used free")

    def _disk_usage(path):
        text = str(path)
        if text.startswith(str(tight)):
            return usage(1 * GB, 1 * GB, 0)
        return usage(9000 * GB, 1000 * GB, 8000 * GB)

    monkeypatch.setattr(shutil, "disk_usage", _disk_usage)
    monkeypatch.setattr(tuning, "_psutil_memory", lambda: (2048 * GB, 2048 * GB))
    monkeypatch.setattr(tuning, "cgroup_memory_limit", lambda: None)
    for var in ("HF_XET_HIGH_PERFORMANCE", "HF_XET_HP", "UNSLOTH_XET_FORCE_CAPS"):
        monkeypatch.delenv(var, raising = False)
    monkeypatch.setenv("HF_HUB_CACHE", str(roomy / "hub"))
    monkeypatch.setenv(key, str(64 * GB))
    monkeypatch.setattr(tuning, "_SEEDED_INTO_ENVIRON", {key: str(64 * GB)}, raising = False)

    holding = threading.Event()
    done = threading.Event()

    def _other_spawn():
        # Mimics the spawn window: another child's value is briefly in our environment.
        with xf._SPAWN_ENV_LOCK:
            os.environ[key] = str(7 * GB)
            holding.set()
            done.wait(5.0)
            os.environ[key] = str(64 * GB)

    peer = threading.Thread(target = _other_spawn, daemon = True)
    peer.start()
    assert holding.wait(5.0), "the peer never took the spawn lock"

    rec: dict = {}
    monkeypatch.setattr(xf, "_CTX", _FakeCtx(rec, {"ok": True, "path": "/cache/x"}))
    waiter = threading.Timer(0.4, done.set)
    waiter.start()
    try:
        xf._run_download_attempt(
            DL_REPO, kind = "snapshot",
            params = {"repo_id": DL_REPO, "cache_dir": str(tight / "hub")}, token = None,
            repo_type = "model", disable_xet = False, cancel_event = None,
            stall_timeout = 0.2, interval = 0.05, grace_period = 0.2, on_status = None,
        )
    finally:
        waiter.cancel()
        done.set()
        peer.join(5.0)
    assert int(rec["xet"][key]) == 1 * GB, "the child was sized from the peer's overlay"



def test_http_retry_backoff_rejects_non_finite_and_clamps(monkeypatch):
    """nan/inf pass a value<0 check but break time.sleep and Event.wait."""
    for raw in ("nan", "NaN", "inf", "-inf", "Infinity", "1e999"):
        monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", raw)
        assert xf._http_retry_backoff() == xf.DEFAULT_HTTP_RETRY_BACKOFF, raw
    for raw, expected in (("0", 0.0), ("1.5", 1.5), ("  2.5  ", 2.5)):
        monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", raw)
        assert xf._http_retry_backoff() == expected, raw
    monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", "999999999")
    assert xf._http_retry_backoff() == xf._MAX_HTTP_RETRY_BACKOFF
    for raw in ("nan", "inf", "999999999"):
        monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", raw)
        delay = xf._http_retry_backoff()
        assert math.isfinite(delay) and 0 <= delay <= xf._MAX_HTTP_RETRY_BACKOFF, raw


def test_env_seconds_rejects_non_finite(monkeypatch):
    """nan makes every deadline comparison False; inf raises OverflowError."""
    for raw in ("nan", "inf", "-inf"):
        monkeypatch.setenv("UNSLOTH_XET_STALL_TIMEOUT", raw)
        assert xf._env_seconds("UNSLOTH_XET_STALL_TIMEOUT", 30.0) == 30.0, raw
    monkeypatch.setenv("UNSLOTH_XET_STALL_TIMEOUT", "12.5")
    assert xf._env_seconds("UNSLOTH_XET_STALL_TIMEOUT", 30.0) == 12.5


def test_a_proven_stall_outranks_a_later_unproven_fault(monkeypatch):
    outcomes = []
    monkeypatch.setattr(
        xf, "_record_xet_outcome", lambda ok, reason = "": outcomes.append((ok, reason))
    )
    fake = _install(monkeypatch, [
        ("stall", "no progress for 30s after 1.2 GB"),
        ("retryable_error", "503"),
        ("retryable_error", "503"),
        ("retryable_error", "503"),
    ])
    with pytest.raises(xf.DownloadTransportError):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert [c.disable_xet for c in fake.calls] == [False, False, True, True]
    assert len(outcomes) == 1 and outcomes[0][0] is False, outcomes
    assert "stall" in outcomes[0][1].lower(), outcomes


def test_a_proven_stall_survives_a_crash_on_the_second_xet_child(monkeypatch):
    outcomes = []
    monkeypatch.setattr(
        xf, "_record_xet_outcome", lambda ok, reason = "": outcomes.append((ok, reason))
    )
    _install(monkeypatch, [
        ("stall", "no progress for 30s after 1.2 GB"),
        ("crashed", "died"),
        ("crashed", "died"),
        ("crashed", "died"),
    ])
    with pytest.raises(xf.DownloadTransportError):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)
    assert len(outcomes) == 1 and "stall" in outcomes[0][1].lower(), outcomes


@pytest.mark.parametrize(
    "verdict, payload",
    [
        ("stall", None),
        ("error", "RepositoryNotFoundError: gone"),
        ("retryable_error", "503"),
        ("crashed", "died"),
    ],
)
def test_cancel_wins_over_every_failure_verdict(monkeypatch, verdict, payload):
    outcomes = []
    monkeypatch.setattr(xf, "_record_xet_outcome", lambda ok, reason = "": outcomes.append(ok))
    cancel = threading.Event()
    fake = _install(monkeypatch, [(verdict, payload), ("ok", "/cache/x")])
    original = fake.__call__

    def _cancel_after_first(*args, **kwargs):
        result = original(*args, **kwargs)
        cancel.set()
        return result

    monkeypatch.setattr(xf, "_run_download_attempt", _cancel_after_first)
    with pytest.raises(RuntimeError, match = "Cancelled"):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None, cancel_event = cancel)
    assert len(fake.calls) == 1, "a cancelled download must not buy another child"
    assert outcomes == [], "a cancel says nothing about this machine's Xet"


def test_cancel_skips_the_destructive_pre_http_purge(monkeypatch):
    purges = []
    monkeypatch.setattr(xf, "_default_prepare_for_http", lambda *a, **k: purges.append(1))
    cancel = threading.Event()
    fake = _install(monkeypatch, [("retryable_error", "503"), ("ok", "/cache/x")])
    original = fake.__call__

    def _cancel_after_first(*args, **kwargs):
        result = original(*args, **kwargs)
        cancel.set()
        return result

    monkeypatch.setattr(xf, "_run_download_attempt", _cancel_after_first)
    with pytest.raises(RuntimeError, match = "Cancelled"):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None, cancel_event = cancel)
    assert purges == [], "no destructive purge after a cancel"


def test_unknown_terminal_error_after_a_transport_fault_stays_guard_class(monkeypatch):
    _install(monkeypatch, [
        ("retryable_error", "RuntimeError: CAS Client Error"),
        ("error", "SomeBrandNewHubError: unrecognized"),
    ])
    with pytest.raises(xf.DownloadStallError):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)


def test_a_known_deterministic_error_still_preserves_its_type(monkeypatch):
    from huggingface_hub.errors import RepositoryNotFoundError

    _install(monkeypatch, [
        ("retryable_error", "RuntimeError: CAS Client Error"),
        ("error", "RepositoryNotFoundError: no such repo"),
    ])
    with pytest.raises(RepositoryNotFoundError):
        xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None)


def test_local_oserror_under_the_xet_cache_dir_is_deterministic():
    """str(OSError) embeds the path, which contains 'xet', so OSErrors are judged by class."""
    denied = PermissionError(
        13, "Permission denied", "/home/u/.cache/huggingface/xet/chunk-cache/ab/cd"
    )
    assert xf._is_retryable_download_error(denied, on_xet = True) is False
    assert xf._is_retryable_download_error(denied, on_xet = False) is False

    readonly = OSError(30, "Read-only file system", "/home/u/.cache/huggingface/xet/staging")
    assert xf._is_retryable_download_error(readonly, on_xet = True) is False

    for exc in (
        ConnectionResetError(104, "Connection reset by peer"),
        TimeoutError(110, "Connection timed out"),
        BrokenPipeError(32, "Broken pipe"),
    ):
        assert xf._is_retryable_download_error(exc, on_xet = True) is True, exc
        assert xf._is_retryable_download_error(exc, on_xet = False) is True, exc

    full = OSError(errno.ENOSPC, "No space left on device", "/home/u/.cache/huggingface/hub/blob")
    assert xf._is_retryable_download_error(full, on_xet = True) is False
    assert xf._is_retryable_download_error(full, on_xet = False) is False


def test_control_flow_exceptions_are_never_transport_faults():
    for exc in (KeyboardInterrupt(), SystemExit(1), GeneratorExit()):
        assert xf._is_retryable_download_error(exc, on_xet = True) is False, exc
        assert xf._is_retryable_download_error(exc, on_xet = False) is False, exc

def _stall_then_fault_then(monkeypatch, final):
    outcomes = []
    monkeypatch.setenv("UNSLOTH_XET_ATTEMPTS", "2")
    monkeypatch.setenv("UNSLOTH_HTTP_ATTEMPTS", "1")
    monkeypatch.setattr(xf, "_record_xet_outcome", lambda ok, reason = "": outcomes.append(ok))
    monkeypatch.setattr(xf, "_default_prepare_for_http", lambda *a, **k: None)
    monkeypatch.setattr(xf, "has_active_incomplete_blobs", lambda *a, **k: False)
    _install(monkeypatch, [("stall", "no progress for 30s after 1.2 GB"),
                           ("retryable_error", "503"), final])
    return outcomes


def test_a_proven_stall_is_charged_when_http_also_returns_an_incomplete_snapshot(monkeypatch):
    monkeypatch.setattr(xf, "_snapshot_payload_incomplete", lambda p, **k: p == "INCOMPLETE")
    outcomes = _stall_then_fault_then(monkeypatch, ("ok", "INCOMPLETE"))
    with pytest.raises(xf.DownloadStallError):
        xf.snapshot_download_with_xet_fallback(DL_REPO, token = None)
    assert outcomes == [False], "the proven Xet stall was dropped on the way out"


def test_a_proven_stall_is_charged_when_http_stalls_too(monkeypatch):
    outcomes = _stall_then_fault_then(monkeypatch, ("stall", "no progress for 30s after 1 GB"))
    with pytest.raises(xf.DownloadStallError):
        xf.snapshot_download_with_xet_fallback(DL_REPO, token = None)
    assert outcomes == [False], "the proven Xet stall was dropped on the way out"


def test_an_unproven_failure_is_still_dropped_on_those_same_doors(monkeypatch):
    outcomes = []
    monkeypatch.setenv("UNSLOTH_XET_ATTEMPTS", "2")
    monkeypatch.setenv("UNSLOTH_HTTP_ATTEMPTS", "1")
    monkeypatch.setattr(xf, "_record_xet_outcome", lambda ok, reason = "": outcomes.append(ok))
    monkeypatch.setattr(xf, "_default_prepare_for_http", lambda *a, **k: None)
    monkeypatch.setattr(xf, "has_active_incomplete_blobs", lambda *a, **k: False)
    _install(monkeypatch, [("retryable_error", "503"), ("retryable_error", "503"),
                           ("stall", "no progress for 30s after 1 GB")])
    with pytest.raises(xf.DownloadStallError):
        xf.snapshot_download_with_xet_fallback(DL_REPO, token = None)
    assert outcomes == [], "a fault both rungs met is not evidence against this machine's Xet"

def test_a_partial_the_purge_could_not_scope_still_holds_the_latch(monkeypatch, tmp_path):
    blobs = tmp_path / xf.repo_cache_dir_name("model", DL_REPO) / "blobs"
    blobs.mkdir(parents = True)
    # This partial is not owned by this download's child, so the purge spares it.
    stale = blobs / f"deadbeef{xf.INCOMPLETE_SUFFIX}"
    with open(stale, "wb") as fh:
        fh.truncate(64 * 1024 * 1024)
        fh.seek(64 * 1024 * 1024 - 4)
        fh.write(b"tail")
    monkeypatch.setattr(xf, "hf_cache_root", lambda *a, **k: tmp_path)
    monkeypatch.setattr(xf, "_default_prepare_for_http", lambda *a, **k: None)
    monkeypatch.setattr(xf, "has_active_incomplete_blobs", lambda *a, **k: True)
    fake = _install(
        monkeypatch,
        [("stall", "no progress for 30s after 1.2 GB"), ("retryable_error", "503"),
         ("retryable_error", "503"), ("ok", "/cache/x")],
        owned_incomplete = {f"cafebabe{xf.INCOMPLETE_SUFFIX}"},
    )
    monkeypatch.setenv("UNSLOTH_XET_ATTEMPTS", "1")
    monkeypatch.setenv("UNSLOTH_HTTP_ATTEMPTS", "3")
    monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", "0")
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None) == "/cache/x"
    assert stale.exists(), "the purge is scoped, so this partial is still there"
    http_forces = [c.force_download for c in fake.calls if c.disable_xet]
    assert all(http_forces), (
        f"a surviving sparse partial was handed to an unforced HTTP child: {http_forces}"
    )


def _sparse(path, size = 64 * 1024 * 1024):
    with open(path, "wb") as fh:
        fh.truncate(size)
        fh.seek(size - 4)
        fh.write(b"tail")
    return path


def _repo_cache(tmp_path, monkeypatch, repo_id = "o/r"):
    """A real directory tree, so the scan's own repo-dir selection runs."""
    blobs = tmp_path / xf.repo_cache_dir_name("model", repo_id) / "blobs"
    blobs.mkdir(parents = True)
    monkeypatch.setattr(xf, "hf_cache_root", lambda *a, **k: tmp_path)
    return blobs


def test_an_unreadable_cache_root_reports_unknown_not_empty(tmp_path, monkeypatch):
    _repo_cache(tmp_path, monkeypatch)
    assert xf._incomplete_partial_names("model", "o/r", str(tmp_path)) == set()

    def _boom(*a, **k):
        raise OSError(13, "Permission denied")

    monkeypatch.setattr(pathlib.Path, "iterdir", _boom)
    assert xf._incomplete_partial_names("model", "o/r", str(tmp_path)) is None

    monkeypatch.undo()
    monkeypatch.setattr(xf, "hf_cache_root", lambda *a, **k: tmp_path / "gone-during-remount")
    assert xf._incomplete_partial_names("model", "o/r", str(tmp_path)) is None, (
        "a vanished cache root is a remount, not evidence that the partial was cleaned up"
    )


def test_a_surviving_partial_holds_the_latch_however_whole_it_looks(tmp_path, monkeypatch):
    blobs = _repo_cache(tmp_path, monkeypatch, DL_REPO)
    whole = blobs / f"aaaa{xf.INCOMPLETE_SUFFIX}"
    whole.write_bytes(b"x" * 4096)
    assert xf._incomplete_partial_names("model", DL_REPO, str(tmp_path)) == {whole.name}

    monkeypatch.setattr(xf, "_default_prepare_for_http", lambda *a, **k: None)
    monkeypatch.setattr(xf, "has_active_incomplete_blobs", lambda *a, **k: True)
    monkeypatch.setenv("UNSLOTH_XET_ATTEMPTS", "1")
    monkeypatch.setenv("UNSLOTH_HTTP_ATTEMPTS", "3")
    monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", "0")
    fake = _install(
        monkeypatch,
        [("retryable_error", "503"), ("retryable_error", "503"),
         ("retryable_error", "503"), ("ok", "/cache/x")],
    )
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None) == "/cache/x"
    http_forces = [c.force_download for c in fake.calls if c.disable_xet]
    assert all(http_forces), f"a surviving partial was handed to a resuming child: {http_forces}"

    whole.unlink()
    assert xf._incomplete_partial_names("model", DL_REPO, str(tmp_path)) == set(), (
        "once nothing is left there is nothing to resume over, which is the one safe release"
    )


def test_the_repo_dir_scan_fails_closed_when_the_root_flaps(tmp_path, monkeypatch):
    """The root is listed only once, since a re-listing could flap and release the guard."""
    blobs = _repo_cache(tmp_path, monkeypatch)
    (blobs / f"aaaa{xf.INCOMPLETE_SUFFIX}").write_bytes(b"x")
    assert xf._incomplete_partial_names("model", "o/r", str(tmp_path)) is not None

    real_iterdir = pathlib.Path.iterdir
    listings = {"n": 0}

    def _counting(self):
        if self == tmp_path:
            listings["n"] += 1
        return real_iterdir(self)

    monkeypatch.setattr(pathlib.Path, "iterdir", _counting)
    xf._incomplete_partial_names("model", "o/r", str(tmp_path))
    assert listings["n"] == 1, (
        f"the root must be enumerated exactly once, not {listings['n']} times; a second listing is "
        "where the swallowed OSError used to turn a flap into an empty set"
    )

    def _boom(self):
        if self == tmp_path:
            raise OSError(13, "Permission denied")
        return real_iterdir(self)

    monkeypatch.setattr(pathlib.Path, "iterdir", _boom)
    assert xf._incomplete_partial_names("model", "o/r", str(tmp_path)) is None, (
        "a root that stopped being readable is not evidence the partial was cleaned up"
    )


def test_a_partial_appearing_after_a_release_re_arms_the_guard(tmp_path, monkeypatch):
    blobs = _repo_cache(tmp_path, monkeypatch, DL_REPO)
    partial = blobs / f"aaaa{xf.INCOMPLETE_SUFFIX}"
    partial.write_bytes(b"x" * 16)
    monkeypatch.setattr(xf, "_default_prepare_for_http", lambda *a, **k: None)
    monkeypatch.setattr(xf, "has_active_incomplete_blobs", lambda *a, **k: True)
    monkeypatch.setenv("UNSLOTH_XET_ATTEMPTS", "1")
    monkeypatch.setenv("UNSLOTH_HTTP_ATTEMPTS", "4")
    monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", "0")

    real = xf._incomplete_partial_names

    def _staged(*a, **k):
        # Staged on HTTP children, not the probe: gone by the first, recreated by the third.
        http_children = len([c for c in fake.calls if c.disable_xet])
        if http_children == 1 and partial.exists():
            partial.unlink()
        elif http_children == 3 and not partial.exists():
            partial.write_bytes(b"y" * 16)
        return real(*a, **k)

    monkeypatch.setattr(xf, "_incomplete_partial_names", _staged)
    fake = _install(
        monkeypatch,
        [("retryable_error", "503"), ("retryable_error", "503"),
         ("retryable_error", "503"), ("retryable_error", "503"), ("ok", "/cache/x")],
    )
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None) == "/cache/x"
    http_forces = [c.force_download for c in fake.calls if c.disable_xet]
    assert http_forces[0] is True, "the first HTTP child re-downloads cleanly"
    assert False in http_forces, "the guard must release once the partial is gone"
    assert http_forces[-1] is True, (
        f"a partial that reappeared after the release must re-arm the guard: {http_forces}"
    )


def test_hub_short_download_error_spends_the_http_retry_budget():
    msg = (
        "Consistency check failed: file should be of size 100 but has size 40 (model.safetensors).\n"
        "This is usually due to network issues while downloading the file. "
        "Please retry with `force_download=True`."
    )
    assert xf._is_retryable_download_error(EnvironmentError(msg), on_xet = False) is True
    local = PermissionError(13, "Permission denied", "/home/u/.cache/huggingface/xet/chunks")
    assert xf._is_retryable_download_error(local, on_xet = True) is False


def _held_then_http(monkeypatch, first, http_first):
    outcomes = []
    monkeypatch.setenv("UNSLOTH_XET_ATTEMPTS", "1")
    monkeypatch.setenv("UNSLOTH_HTTP_ATTEMPTS", "2")
    monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", "0")
    monkeypatch.setattr(xf, "_record_xet_outcome", lambda ok, reason = "": outcomes.append(ok))
    monkeypatch.setattr(xf, "_default_prepare_for_http", lambda *a, **k: None)
    monkeypatch.setattr(xf, "has_active_incomplete_blobs", lambda *a, **k: False)
    _install(monkeypatch, [first, http_first, ("ok", "/cache/x")])
    return outcomes


def test_an_http_crash_clears_an_unproven_xet_reason(monkeypatch):
    outcomes = _held_then_http(
        monkeypatch, ("retryable_error", "503"), ("crashed", "exited (code=-9) without a result")
    )
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None) == "/cache/x"
    assert outcomes == [], "a fault both rungs met is not evidence against this machine's Xet"


def test_an_http_crash_after_a_xet_crash_also_clears(monkeypatch):
    outcomes = _held_then_http(
        monkeypatch, ("crashed", "exited (code=-9) without a result"),
        ("crashed", "exited (code=-9) without a result"),
    )
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None) == "/cache/x"
    assert outcomes == []


def test_an_http_crash_does_not_clear_a_proven_stall(monkeypatch):
    outcomes = _held_then_http(
        monkeypatch, ("stall", "no progress for 30s after 1.2 GB"),
        ("crashed", "exited (code=-9) without a result"),
    )
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None) == "/cache/x"
    assert outcomes == [False], "the proven stall was dropped"


def test_a_lone_xet_fault_rescued_by_http_is_still_charged(monkeypatch):
    outcomes = _held_then_http(
        monkeypatch, ("retryable_error", "503"), ("ok", "/cache/x")
    )
    assert xf.hf_hub_download_with_xet_fallback(DL_REPO, FILE, None) == "/cache/x"
    assert outcomes == [False]


def _unknown_on_http(monkeypatch, *, health_demote = False, user_disable = False):
    for var in ("UNSLOTH_DISABLE_XET", "HF_HUB_DISABLE_XET", "UNSLOTH_STABLE_DOWNLOADS"):
        monkeypatch.delenv(var, raising = False)
    if user_disable:
        monkeypatch.setenv("UNSLOTH_DISABLE_XET", "1")
    monkeypatch.setenv("UNSLOTH_XET_ATTEMPTS", "1")
    monkeypatch.setenv("UNSLOTH_HTTP_ATTEMPTS", "1")
    monkeypatch.setattr(xf, "_default_prepare_for_http", lambda *a, **k: None)
    monkeypatch.setattr(xf, "has_active_incomplete_blobs", lambda *a, **k: False)
    monkeypatch.setattr(xf, "_record_xet_outcome", lambda ok, reason = "": None)
    if health_demote:
        demoted = _types.SimpleNamespace(use_xet = False, reason = "recent failures")
        monkeypatch.setattr(xf, "_xet_health_or_none", lambda *a, **k: demoted)
    else:
        monkeypatch.setattr(xf, "_xet_health_or_none", lambda *a, **k: None)
    script = [("error", "SomeBrandNewHubError: kaboom")]
    if not (health_demote or user_disable):
        script.insert(0, ("retryable_error", "503"))
    _install(monkeypatch, script)


def test_a_health_demotion_to_http_keeps_unknown_errors_inside_the_guard(monkeypatch):
    """Health demotion leaves Xet enabled for the caller's fallback, so unknown errors stay wrapped."""
    _unknown_on_http(monkeypatch, health_demote = True)
    with pytest.raises(xf.DownloadStallError):
        xf.snapshot_download_with_xet_fallback(DL_REPO, token = None)


def test_an_explicit_user_disable_still_surfaces_unknown_errors_unchanged(monkeypatch):
    """A user-level disable keeps the in-process fallback Xet-free, so errors are not wrapped."""
    _unknown_on_http(monkeypatch, user_disable = True)
    with pytest.raises(RuntimeError) as exc:
        xf.snapshot_download_with_xet_fallback(DL_REPO, token = None)
    assert not isinstance(exc.value, xf.DownloadStallError)


def test_falling_back_from_xet_still_keeps_unknown_errors_inside_the_guard(monkeypatch):
    _unknown_on_http(monkeypatch)
    with pytest.raises(xf.DownloadStallError):
        xf.snapshot_download_with_xet_fallback(DL_REPO, token = None)


def test_remote_entry_not_found_keeps_its_type_across_spawn():
    """huggingface_hub 1.x raises this for a remote 404; callers catch EntryNotFoundError."""
    errors = pytest.importorskip("huggingface_hub.errors")
    if not hasattr(errors, "RemoteEntryNotFoundError"):
        pytest.skip(reason = "huggingface_hub < 1.0 has no RemoteEntryNotFoundError; a remote 404 raises EntryNotFoundError")
    assert "RemoteEntryNotFoundError" in xf._DETERMINISTIC_ERROR_NAMES
    with pytest.raises(errors.EntryNotFoundError) as info:
        xf._raise_child_error(
            "RemoteEntryNotFoundError: 404 Client Error.\n\nEntry Not Found for url: https://huggingface.co/o/r/resolve/main/x"
        )
    assert type(info.value) is errors.RemoteEntryNotFoundError
    assert "Entry Not Found" in str(info.value)
    assert xf._is_retryable_download_error(info.value, on_xet = True) is False


def test_every_hub_not_found_error_keeps_its_type_across_spawn():
    errors = pytest.importorskip("huggingface_hub.errors")
    names = [
        n for n in ("RepositoryNotFoundError", "RevisionNotFoundError", "EntryNotFoundError",
                    "RemoteEntryNotFoundError", "LocalEntryNotFoundError", "GatedRepoError")
        if hasattr(errors, n)
    ]
    for name in names:
        with pytest.raises(getattr(errors, name)) as info:
            xf._raise_child_error(f"{name}: 404 for url https://huggingface.co/o/r")
        assert type(info.value).__name__ == name
