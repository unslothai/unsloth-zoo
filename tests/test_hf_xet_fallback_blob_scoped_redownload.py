# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import hashlib
import json
import os
import queue
import sys
import threading
import time
import types as _types
from pathlib import Path

import pytest

from unsloth_zoo_downloads import hf_cache_state as hcs
from unsloth_zoo_downloads import hf_xet_fallback as xf


REPO = "Qwen/Qwen3.5-9B"
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
REPO_DIR = "models--Qwen--Qwen3.5-9B"
INTACT = (
    "config.json",
    "model.safetensors.index.json",
    "model-00001-of-00002.safetensors",
)
IN_FLIGHT = "model-00002-of-00002.safetensors"
STALL = "Download appears stalled (xet transport) -- no progress for 30s"


def _blob_name(filename: str) -> str:
    return hashlib.sha256(filename.encode()).hexdigest()


def _file_bytes(name: str) -> bytes:
    if name == "config.json":
        return json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}).encode()
    if name == "model.safetensors.index.json":
        return json.dumps({
            "metadata": {"total_size": 2048},
            "weight_map": {
                "model.layers.0.weight": "model-00001-of-00002.safetensors",
                "model.layers.1.weight": "model-00002-of-00002.safetensors",
            },
        }).encode()
    return b"\xa5" * 1024


def _build_cache(root: Path, *, partial_age_s: float, extra_partial: str = None) -> Path:
    repo = root / REPO_DIR
    blobs, snap, refs = repo / "blobs", repo / "snapshots" / REV, repo / "refs"
    for directory in (blobs, snap, refs):
        directory.mkdir(parents = True, exist_ok = True)
    (refs / "main").write_text(REV)
    for name in INTACT:
        blob = blobs / _blob_name(name)
        blob.write_bytes(_file_bytes(name))
        (snap / name).symlink_to(os.path.relpath(blob, snap))
    partial = blobs / (_blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX)
    partial.write_bytes(b"\xa5" * 512)
    os.utime(partial, (time.time() - partial_age_s, time.time() - partial_age_s))
    (snap / IN_FLIGHT).symlink_to(os.path.relpath(blobs / _blob_name(IN_FLIGHT), snap))
    if extra_partial is not None:
        other = blobs / (_blob_name(extra_partial) + xf.INCOMPLETE_SUFFIX)
        other.write_bytes(b"\x00" * 128)
        os.utime(other, (time.time() - 5.0, time.time() - 5.0))
    return snap


def _held(root: Path, name: str, repo_dir: str = REPO_DIR) -> str:
    return xf._normalized_partial_key(root / repo_dir / "blobs" / name)


def _identity(root: Path) -> dict:
    blobs = root / REPO_DIR / "blobs"
    out = {}
    for name in INTACT:
        try:
            st = (blobs / _blob_name(name)).stat()
            out[name] = (st.st_ino, st.st_mtime_ns)
        except OSError:
            out[name] = None
    return out


class _Attempt:
    """Hub skips a resolvable pointer only without force_download (huggingface_hub 1.31 file_download.py)."""

    def __init__(self, root: Path, results, owned = None):
        self.root = root
        self._results = list(results)
        self.owned = owned
        self.calls: list = []
        self.fetched: list = []

    def __call__(self, repo_id, *, kind, params, token, repo_type, disable_xet,
                 cancel_event, stall_timeout, interval, grace_period, on_status):
        self.calls.append(_types.SimpleNamespace(
            disable_xet = disable_xet, force_download = params.get("force_download"),
            restart_partials = bool(params.get("_restart_partials")),
        ))
        kind_result, payload = self._results[len(self.calls) - 1]
        if self.owned is not None and kind_result == "stall":
            params["_owned_incomplete_blobs"] = set(self.owned)
        if kind_result == "ok":
            self._fetch(bool(params.get("force_download")))
        return (kind_result, payload)

    def _fetch(self, force_download: bool) -> None:
        blobs = self.root / REPO_DIR / "blobs"
        snap = self.root / REPO_DIR / "snapshots" / REV
        for name in INTACT + (IN_FLIGHT,):
            pointer = snap / name
            if pointer.exists() and not force_download:
                continue                     # follows the link: a dangling one is not cached
            blob = blobs / _blob_name(name)
            try:
                if blob.exists():
                    blob.unlink()
                blob.write_bytes(_file_bytes(name))
                if pointer.is_symlink():
                    pointer.unlink()
                pointer.symlink_to(os.path.relpath(blob, snap))
            except OSError:
                continue
            self.fetched.append(name)


@pytest.fixture(autouse = True)
def _hermetic(monkeypatch):
    monkeypatch.setenv("UNSLOTH_XET_ATTEMPTS", "1")
    monkeypatch.setenv("UNSLOTH_HTTP_RETRY_BACKOFF", "0")
    monkeypatch.delenv("UNSLOTH_DISABLE_XET", raising = False)
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising = False)
    monkeypatch.setattr(xf, "_record_xet_outcome", lambda ok, reason = "": None)
    monkeypatch.setattr(xf, "_xet_health_or_none", lambda: None)
    monkeypatch.setattr(xf, "_xet_failure_reason", lambda summary: summary)


def _run_ladder(
    monkeypatch,
    root: Path,
    *,
    owned = None,
    inject_hook: bool = False,
    caller_force: bool = False,
    results = None,
) -> _Attempt:
    snap = root / REPO_DIR / "snapshots" / REV
    attempt = _Attempt(
        root, results if results is not None else [("stall", STALL), ("ok", str(snap))],
        owned = owned,
    )
    monkeypatch.setattr(xf, "_run_download_attempt", attempt)
    # The walk is stubbed because a real one is not neutral: sd-pam is non-dumpable.
    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: set())
    monkeypatch.setattr(xf, "_live_writer_walk_was_complete", lambda: True)
    monkeypatch.setattr(xf, "_live_writer_walk_missed_our_own_uid", lambda: False)
    hook_calls: list = []
    params = {
        "repo_id": REPO,
        "revision": REV,
        "cache_dir": str(root),
        "allow_patterns": None,
        "ignore_patterns": None,
        "force_download": caller_force,
    }
    out = xf._download_with_xet_fallback(
        repo_id = REPO,
        label = REPO,
        kind = "snapshot",
        params = params,
        token = None,
        repo_type = "model",
        cancel_event = None,
        stall_timeout = 30.0,
        interval = 0.05,
        grace_period = 0.1,
        on_status = None,
        prepare_for_http_fn = (
            (lambda rt, rid: hook_calls.append((rt, rid))) if inject_hook else None
        ),
    )
    attempt.returned = out
    attempt.hook_calls = hook_calls
    return attempt


def _http_force(attempt: _Attempt) -> bool:
    http = [c for c in attempt.calls if c.disable_xet]
    assert http, "the ladder never reached the HTTP rung"
    return bool(http[0].force_download)


def _partials(root: Path) -> list:
    blobs = root / REPO_DIR / "blobs"
    return sorted(p.name for p in blobs.iterdir() if p.name.endswith(xf.INCOMPLETE_SUFFIX))


def test_stale_partial_outside_the_ownership_set_does_not_force_the_whole_repo(
    monkeypatch, tmp_path
):
    snap = _build_cache(tmp_path, partial_age_s = 1800.0, extra_partial = "vocab.json")
    before = _identity(tmp_path)
    attempt = _run_ladder(
        monkeypatch, tmp_path,
        owned = [_blob_name("vocab.json") + xf.INCOMPLETE_SUFFIX],
    )
    assert attempt.returned == str(snap)
    assert _http_force(attempt) is False, "a removable partial must not force a repo-wide re-download"
    assert _partials(tmp_path) == [], "the blob at fault is gone, so a resume cannot reach it"
    assert attempt.fetched == [IN_FLIGHT], "only the file whose blob was a partial"
    assert _identity(tmp_path) == before, "no completed blob may be rewritten"


def test_injected_prepare_hook_declining_still_scopes_the_force_to_the_blob(monkeypatch, tmp_path):
    snap = _build_cache(tmp_path, partial_age_s = 20.0)
    before = _identity(tmp_path)
    attempt = _run_ladder(
        monkeypatch, tmp_path, inject_hook = True,
        owned = [_blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX],
    )
    assert attempt.hook_calls == [("model", REPO)], "the injected hook still owns the purge"
    assert attempt.returned == str(snap)
    assert _http_force(attempt) is False
    assert _partials(tmp_path) == []
    assert attempt.fetched == [IN_FLIGHT]
    assert _identity(tmp_path) == before


def test_a_partial_that_may_belong_to_a_live_sibling_is_kept_and_its_file_restarted(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 10.0)
    before = _identity(tmp_path)
    attempt = _run_ladder(monkeypatch, tmp_path, owned = None)
    assert _http_force(attempt) is False, "completed files must not be fetched again"
    assert attempt.calls[-1].restart_partials is True, "the partial must never be resumed"
    assert _identity(tmp_path) == before
    assert _partials(tmp_path) == [_blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX], (
        "a possibly-live sibling's partial must survive"
    )


def test_an_unclearable_partial_restarts_its_file(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 1800.0)
    real_unlink = Path.unlink

    def _locked(self, *args, **kwargs):
        if self.name.endswith(xf.INCOMPLETE_SUFFIX):
            raise PermissionError(13, "The process cannot access the file")
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", _locked)
    attempt = _run_ladder(
        monkeypatch, tmp_path, owned = [_blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX],
    )
    monkeypatch.undo()
    assert _http_force(attempt) is False
    assert attempt.calls[-1].restart_partials is True
    assert _partials(tmp_path) == [_blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX]


def test_an_uninspectable_cache_after_the_clear_still_forces(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 1800.0)
    monkeypatch.setattr(xf, "_incomplete_partial_names", lambda *a, **k: None)
    attempt = _run_ladder(monkeypatch, tmp_path, inject_hook = True, owned = None)
    assert _http_force(attempt) is True


def test_the_scoped_clear_keeps_a_caller_requested_force_download(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 1800.0)
    attempt = _run_ladder(
        monkeypatch, tmp_path, caller_force = True,
        owned = [_blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX],
    )
    assert [c.force_download for c in attempt.calls] == [True, True]


def test_the_latch_still_holds_while_a_partial_survives(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 10.0)
    snap = tmp_path / REPO_DIR / "snapshots" / REV
    attempt = _run_ladder(
        monkeypatch, tmp_path, owned = None,
        results = [("stall", STALL), ("crashed", "died in HEAD"), ("ok", str(snap))],
    )
    assert [c.restart_partials for c in attempt.calls] == [False, True, True]
    assert [c.force_download for c in attempt.calls] == [False, False, False]


def test_a_cancel_at_the_stall_runs_no_clearance_at_all(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 1800.0)
    before = _identity(tmp_path)
    attempt = _Attempt(tmp_path, [("stall", STALL)])
    cancel = threading.Event()

    def _stall_then_cancel(*args, **kwargs):
        result = attempt(*args, **kwargs)
        cancel.set()
        return result

    monkeypatch.setattr(xf, "_run_download_attempt", _stall_then_cancel)
    with pytest.raises(RuntimeError, match = "Cancelled"):
        xf._download_with_xet_fallback(
            repo_id = REPO, label = REPO, kind = "snapshot",
            params = {
                "repo_id": REPO, "revision": REV, "cache_dir": str(tmp_path),
                "allow_patterns": None, "ignore_patterns": None, "force_download": False,
            },
            token = None, repo_type = "model", cancel_event = cancel, stall_timeout = 30.0,
            interval = 0.05, grace_period = 0.1, on_status = None, prepare_for_http_fn = None,
        )
    assert len(attempt.calls) == 1, "a cancel buys no further child"
    assert _partials(tmp_path) == [_blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX], (
        "nothing was purged on the way out"
    )
    assert _identity(tmp_path) == before



class _StalledQueue:

    def get(self, timeout = None):
        raise queue.Empty

    def get_nowait(self):
        raise queue.Empty

    def put(self, item):
        pass

    def close(self):
        pass

    def cancel_join_thread(self):
        pass


class _StalledProc:
    def __init__(self, on_start):
        self._on_start = on_start
        self.pid = None          # open files uninspectable, exactly as on Windows
        self.exitcode = None

    def start(self):
        self._on_start()

    def is_alive(self):
        return True

    def join(self, timeout = None):
        pass


def test_a_stalled_snapshot_child_publishes_its_own_new_partial_as_owned(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 1800.0)
    blobs = tmp_path / REPO_DIR / "blobs"
    pre_existing = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    child_partial = _blob_name("model-00001-of-00002.safetensors") + ".child" + xf.INCOMPLETE_SUFFIX

    def _open_partial():
        (blobs / child_partial).write_bytes(b"\xa5" * 256)     # static: the watchdog will trip

    class _Ctx:
        def Process(self, *, target = None, kwargs = None, daemon = None):
            return _StalledProc(_open_partial)

        def Queue(self):
            return _StalledQueue()

    monkeypatch.setattr(xf, "_CTX", _Ctx())
    monkeypatch.setattr(xf, "_terminate_process_group", lambda proc, grace: None)
    # Stubbed because real walks decline, as sd-pam is non-dumpable on systemd.
    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: set())
    monkeypatch.setattr(xf, "_live_writer_walk_was_complete", lambda: True)
    monkeypatch.setattr(xf, "_live_writer_walk_missed_our_own_uid", lambda: False)
    params = {"repo_id": REPO, "revision": REV, "cache_dir": str(tmp_path)}
    kind_result, _ = xf._run_download_attempt(
        REPO, kind = "snapshot", params = params, token = None, repo_type = "model",
        disable_xet = False, cancel_event = None, stall_timeout = 0.3, interval = 0.05,
        grace_period = 0.1, on_status = None,
    )
    assert kind_result == "stall"
    assert params.get("_owned_incomplete_blobs") == {child_partial}, (
        "a snapshot child must claim the partial it created, and only that one"
    )
    assert pre_existing in _partials(tmp_path), "the pre-existing partial is not ours to claim"


def test_the_snapshot_watchdog_still_measures_the_whole_repo(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 10.0)
    seen: list = []

    def _record(**kwargs):
        seen.append(kwargs)
        return threading.Event()

    class _DoneProc:
        pid = 4242
        exitcode = 0

        def start(self):
            pass

        def is_alive(self):
            return False

        def join(self, timeout = None):
            pass

    class _OkQueue:
        def get(self, timeout = None):
            return {"ok": True, "path": "/cache/x"}

        def close(self):
            pass

        def cancel_join_thread(self):
            pass

    class _Ctx:
        def Process(self, *, target = None, kwargs = None, daemon = None):
            return _DoneProc()

        def Queue(self):
            return _OkQueue()

    monkeypatch.setattr(xf, "_CTX", _Ctx())
    monkeypatch.setattr(xf, "start_watchdog", _record)
    for kind in ("snapshot", "file"):
        params = {"repo_id": REPO, "cache_dir": str(tmp_path)}
        if kind == "file":
            params["filename"] = IN_FLIGHT
        xf._run_download_attempt(
            REPO, kind = kind, params = params, token = None, repo_type = "model",
            disable_xet = True, cancel_event = None, stall_timeout = 1.0, interval = 0.05,
            grace_period = 0.1, on_status = None,
        )
    snapshot_kwargs, file_kwargs = seen
    assert snapshot_kwargs["watch_new_partials_only"] is False
    assert snapshot_kwargs["baseline_incomplete_blobs"] is None, (
        "a snapshot keeps the repo-wide measurement"
    )
    assert file_kwargs["watch_new_partials_only"] is True
    assert file_kwargs["baseline_incomplete_blobs"] == {
        _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    }


def test_an_aged_partial_a_live_process_still_holds_open_is_not_cleared(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 1800.0)
    stranger = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    monkeypatch.setattr(
        xf, "_partial_paths_with_a_live_writer", lambda: {_held(tmp_path, stranger)}
    )

    survivors = xf._clear_unsafe_partials_for_http(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
    )
    assert survivors == {stranger}, "an aged partial with a live writer was deleted"
    assert (tmp_path / REPO_DIR / "blobs" / stranger).exists()


def test_an_unreadable_open_file_table_declines_the_unscoped_pass(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 1800.0)
    stranger = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: None)

    survivors = xf._clear_unsafe_partials_for_http(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
    )
    assert survivors == {stranger}
    assert (tmp_path / REPO_DIR / "blobs" / stranger).exists()


def test_our_own_partial_is_cleared_even_with_the_table_unreadable(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 5.0)
    mine = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: None)

    survivors = xf._clear_unsafe_partials_for_http(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
        owned_incomplete_blobs = {mine},
    )
    assert survivors == set()
    assert not (tmp_path / REPO_DIR / "blobs" / mine).exists()


def test_a_writer_busy_in_another_repo_does_not_shield_this_one(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 1800.0)
    stale = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    elsewhere = tmp_path / "models--acme--twin" / "blobs"
    elsewhere.mkdir(parents = True)
    (elsewhere / stale).write_bytes(b"\xa5" * 64)
    monkeypatch.setattr(
        xf,
        "_partial_paths_with_a_live_writer",
        lambda: {_held(tmp_path, stale, repo_dir = "models--acme--twin")},
    )

    survivors = xf._clear_unsafe_partials_for_http(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
    )
    assert survivors == set(), survivors
    assert not (tmp_path / REPO_DIR / "blobs" / stale).exists(), (
        "a stale partial was spared because an unrelated repo was writing the same etag"
    )
    assert (elsewhere / stale).exists(), "the other repo's live partial was touched"


def test_the_stall_paths_writer_set_is_projected_onto_this_repo(tmp_path):
    _build_cache(tmp_path, partial_age_s = 5.0)
    name = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    here = _held(tmp_path, name)
    there = _held(tmp_path, name, repo_dir = "models--acme--twin")

    assert xf._live_writer_names_for_repo({here}, "model", REPO, str(tmp_path)) == {name}
    assert xf._live_writer_names_for_repo({there}, "model", REPO, str(tmp_path)) == set()


def test_the_live_writer_probe_finds_this_processs_own_open_partial(tmp_path):
    blob = tmp_path / ("deadbeef" + xf.INCOMPLETE_SUFFIX)
    blob.write_bytes(b"x")
    with blob.open("ab") as handle:
        handle.write(b"y")
        handle.flush()
        seen = xf._partial_paths_with_a_live_writer()
        if seen is None:
            pytest.skip("this host cannot read the open-file table")
        key = xf._normalized_partial_key(blob)
        assert key in seen, "an open partial was not seen as having a live writer"
        assert blob.name not in seen, "the walk reported a bare name, which two repos can share"
    after = xf._partial_paths_with_a_live_writer()
    assert after is not None and key not in after


def test_clear_unsafe_partials_reports_survivors_and_spares_a_fresh_stranger(monkeypatch, tmp_path):
    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: set())
    _build_cache(tmp_path, partial_age_s = 5.0, extra_partial = "vocab.json")
    blobs = tmp_path / REPO_DIR / "blobs"
    mine = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    stranger = _blob_name("vocab.json") + xf.INCOMPLETE_SUFFIX
    survivors = xf._clear_unsafe_partials_for_http(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
        owned_incomplete_blobs = {mine},
    )
    assert survivors == {stranger}, "ours is cleared even fresh; a fresh stranger is spared"
    assert not (blobs / mine).exists()
    assert (blobs / stranger).exists()
    os.utime(blobs / stranger, (time.time() - 1800.0, time.time() - 1800.0))
    assert xf._clear_unsafe_partials_for_http(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
    ) == set()
    assert xf._clear_unsafe_partials_for_http(
        "model", REPO, cache_dir = str(tmp_path / "gone"), active_grace = 180.0,
    ) is None, "an unreadable cache reports None, never an empty set"


def test_a_baseline_scan_that_failed_is_unknown_rather_than_empty(tmp_path, monkeypatch):
    _build_cache(tmp_path, partial_age_s = 5.0)

    present = xf._baseline_incomplete_blob_names("model", REPO, cache_dir = str(tmp_path))
    assert isinstance(present, set) and present, "a readable cache reports the names it has"

    assert xf._baseline_incomplete_blob_names(
        "model", REPO, cache_dir = str(tmp_path / "no-such-cache"),
    ) == set()

    # Patch _strict_repo_cache_dirs: iter_active_repo_cache_dirs swallows the root's OSError.
    def _boom(*args, **kwargs):
        raise OSError("cache temporarily unreadable")

    monkeypatch.setattr(xf, "_strict_repo_cache_dirs", _boom)
    monkeypatch.setattr(xf, "iter_active_repo_cache_dirs", _boom)
    assert xf._baseline_incomplete_blob_names("model", REPO, cache_dir = str(tmp_path)) is None, (
        "a failed baseline scan must be unknown, not an empty ownership baseline"
    )
    assert xf._active_incomplete_blob_sizes("model", REPO, cache_dir = str(tmp_path)) == {}
    monkeypatch.undo()

    unreadable = tmp_path / "locked"
    unreadable.mkdir()
    (unreadable / REPO_DIR).mkdir()
    os.chmod(unreadable, 0o000)
    try:
        if os.access(unreadable, os.R_OK):
            pytest.skip("this user can read a 0o000 directory (root), so the flap cannot be posed")
        assert xf._baseline_incomplete_blob_names(
            "model", REPO, cache_dir = str(unreadable),
        ) is None, "an unlistable cache root must be unknown, not empty"
    finally:
        os.chmod(unreadable, 0o755)


def test_a_link_that_stops_dangling_before_the_unlink_is_left_alone(monkeypatch, tmp_path):
    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: set())
    snap = _build_cache(tmp_path, partial_age_s = 5.0)
    blobs = tmp_path / REPO_DIR / "blobs"
    (blobs / (_blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX)).unlink()
    orphan = snap / "tokenizer.model"
    target = blobs / _blob_name("tokenizer.model")
    orphan.symlink_to(os.path.relpath(target, snap))
    assert orphan.is_symlink() and not orphan.exists()

    scanned = xf._orphan_snapshot_links_safe_to_clear("model", REPO, str(tmp_path))
    assert "tokenizer.model" in [link.name for link in scanned]

    # Pinning the scan mimics a sibling finishing the blob between eligibility and unlink.
    monkeypatch.setattr(
        xf, "_orphan_snapshot_links_safe_to_clear", lambda *args, **kwargs: [orphan],
    )
    target.write_bytes(_file_bytes("tokenizer.model"))
    assert xf._clear_orphan_snapshot_links("model", REPO, str(tmp_path)) == set()
    assert orphan.is_symlink() and orphan.exists(), (
        "a pointer that had become valid was unlinked, so the cached blob lost its only name"
    )

    target.unlink()
    (blobs / (_blob_name("tokenizer.model") + xf.INCOMPLETE_SUFFIX)).write_bytes(b"\xa5" * 32)
    assert xf._clear_orphan_snapshot_links("model", REPO, str(tmp_path)) == set()
    assert orphan.is_symlink(), "a link whose blob is being written was unlinked"


def test_a_nonce_suffixed_partial_still_says_the_blob_is_being_written(monkeypatch, tmp_path):
    """Per-process nonce partials (huggingface_hub PR 4228) are missed by the exact name."""
    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: set())
    snap = _build_cache(tmp_path, partial_age_s = 5.0)
    blobs = tmp_path / REPO_DIR / "blobs"
    (blobs / (_blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX)).unlink()
    orphan = snap / "tokenizer.model"
    target_name = _blob_name("tokenizer.model")
    orphan.symlink_to(os.path.relpath(blobs / target_name, snap))
    (blobs / f"{target_name}.a1b2c3d4{xf.INCOMPLETE_SUFFIX}").write_bytes(b"\xa5" * 64)

    scanned = [link.name for link in xf._orphan_snapshot_links_safe_to_clear(
        "model", REPO, str(tmp_path),
    )]
    assert "tokenizer.model" not in scanned, scanned
    assert xf._clear_orphan_snapshot_links("model", REPO, str(tmp_path)) == set()
    assert orphan.is_symlink(), "a link whose blob a sibling was writing was unlinked"
    assert xf._broken_link_has_active_partner(orphan, active_grace = 180.0) is True


def test_a_container_that_cannot_see_the_other_pods_processes_declines(monkeypatch, tmp_path):
    """process_iter walks only this PID namespace, so it misses sibling containers sharing the cache."""
    _build_cache(tmp_path, partial_age_s = 1800.0)
    blobs = tmp_path / REPO_DIR / "blobs"
    stale = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: set())
    monkeypatch.setattr(xf, "_process_walk_sees_every_writer", lambda _cache_dir = None: False)

    assert xf._unowned_partials_safe_to_clear("model", REPO, str(tmp_path), 180.0, None) is None
    assert xf._clear_unsafe_partials_for_http(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
    ) == {stale}
    assert (blobs / stale).exists()


def test_the_namespace_test_reads_containerisation_and_the_caches_mount(monkeypatch, tmp_path):
    """Privacy follows the root mount, not st_dev: host bind mounts into LXC/nspawn share it."""
    if os.name == "nt" or not os.path.isdir("/proc"):
        pytest.skip("POSIX containers only")

    monkeypatch.setattr(xf, "hf_cache_root", lambda cache_dir = None: Path("/cache"))
    ROOT_ONLY = "36 25 0:32 / / rw,relatime shared:1 - overlay overlay rw"
    BIND = ROOT_ONLY + "\n41 36 8:1 /srv/models /cache rw,relatime - ext4 /dev/sda1 rw"

    monkeypatch.setattr(xf, "_running_in_a_container", lambda: False)
    monkeypatch.setattr(xf, "_read_proc_text", lambda path: ROOT_ONLY)
    assert xf._process_walk_sees_every_writer(str(tmp_path)) is True, (
        "an ordinary host lost the purge it is entitled to"
    )

    monkeypatch.setattr(xf, "_running_in_a_container", lambda: True)
    assert xf._process_walk_sees_every_writer(str(tmp_path)) is True

    monkeypatch.setattr(xf, "_read_proc_text", lambda path: BIND)
    assert xf._process_walk_sees_every_writer(str(tmp_path)) is False

    monkeypatch.setattr(xf, "_read_proc_text", lambda path: None)
    assert xf._process_walk_sees_every_writer(str(tmp_path)) is False


def test_containerisation_is_not_read_off_optional_markers_alone(monkeypatch, tmp_path):
    """PID 1's name decides, since a cgroup-v2 container may leave no marker; unreadable is not host."""
    if os.name == "nt" or not os.path.isdir("/proc"):
        pytest.skip("POSIX /proc only")

    files = {"/proc/1/cgroup": "0::/init.scope\n", "/proc/1/comm": "systemd\n"}
    monkeypatch.setattr(xf.os.path, "exists", lambda path: False)
    monkeypatch.setattr(xf, "_read_proc_text", lambda path: files.get(str(path)))

    assert xf._running_in_a_container() is False, "an ordinary systemd host read as a container"

    files["/proc/1/cgroup"] = "0::/\n"
    assert xf._running_in_a_container() is True, "a cgroup-v2 container read as the host"

    files["/proc/1/cgroup"] = "0::/init.scope\n"
    files["/proc/1/comm"] = "python3\n"
    assert xf._running_in_a_container() is True, "a container whose PID 1 is its entrypoint"

    files["/proc/1/cgroup"] = "12:pids:/kubepods/burstable/pod123\n"
    files["/proc/1/comm"] = "systemd\n"
    assert xf._running_in_a_container() is True

    del files["/proc/1/cgroup"]
    assert xf._running_in_a_container() is True, "unreadable is not evidence of the host"


def test_a_deletion_time_walk_that_could_not_read_every_process_declines(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 1800.0)
    blobs = tmp_path / REPO_DIR / "blobs"
    stale = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    seen = {"scans": 0}

    def _walk():
        seen["scans"] += 1
        if seen["scans"] == 1:
            xf._LIVE_WRITER_WALK.complete = True
        else:
            xf._LIVE_WRITER_WALK.complete = False
        return set()

    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", _walk)
    monkeypatch.setattr(
        xf, "_cache_is_private_to_this_user", lambda _cache_dir = None, **_kwargs: False,
    )

    survivors = xf._clear_unsafe_partials_for_http(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
    )
    assert seen["scans"] >= 2
    assert (blobs / stale).exists(), (
        "an unreadable process at deletion time did not stop the purge the scan had gated"
    )
    assert survivors == {stale}


def test_a_partial_a_sibling_reopens_after_the_scan_is_not_unlinked(monkeypatch, tmp_path):
    """Hub reuses `<etag>.incomplete`, so a sibling can reopen our dead child's partial."""
    _build_cache(tmp_path, partial_age_s = 1800.0)
    blobs = tmp_path / REPO_DIR / "blobs"
    stale = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX

    seen = {"scans": 0}

    def _walk():
        seen["scans"] += 1
        return set() if seen["scans"] == 1 else {_held(tmp_path, stale)}

    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", _walk)

    survivors = xf._clear_unsafe_partials_for_http(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
    )
    assert seen["scans"] >= 2, "the deletion reused the eligibility scan's reading"
    assert (blobs / stale).exists(), "a partial a live sibling had reopened was unlinked"
    assert survivors == {stale}


def test_an_orphan_snapshot_link_is_cleared_instead_of_forcing_the_whole_repo(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: set())
    snap = _build_cache(tmp_path, partial_age_s = 5.0)
    blobs = tmp_path / REPO_DIR / "blobs"
    mine = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    (blobs / mine).unlink()
    orphan = snap / "tokenizer.model"
    orphan.symlink_to(os.path.relpath(blobs / _blob_name("tokenizer.model"), snap))
    assert orphan.is_symlink() and not orphan.exists()

    # Load by handle: unsloth_zoo/__init__ raises without unsloth.
    assert hcs.has_active_incomplete_blobs("model", REPO, cache_dir = str(tmp_path)) is True
    before = _identity(tmp_path)

    survivors = xf._clear_unsafe_partials_for_http(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
    )
    assert survivors == set(), survivors
    assert not orphan.is_symlink(), "the orphan link survived, so the caller still forces"
    assert hcs.has_active_incomplete_blobs("model", REPO, cache_dir = str(tmp_path)) is False
    assert _identity(tmp_path) == before
    for name in INTACT:
        assert (snap / name).exists(), name


def test_a_dangling_link_whose_partial_is_still_being_written_is_kept(monkeypatch, tmp_path):
    stranger = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    monkeypatch.setattr(
        xf, "_partial_paths_with_a_live_writer", lambda: {_held(tmp_path, stranger)}
    )
    snap = _build_cache(tmp_path, partial_age_s = 1800.0)
    link = snap / IN_FLIGHT
    assert link.is_symlink() and not link.exists()

    survivors = xf._clear_unsafe_partials_for_http(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
    )
    assert survivors == {stranger}
    assert link.is_symlink(), "a link whose blob is mid-download was removed"
    assert (tmp_path / REPO_DIR / "blobs" / stranger).exists()


def test_an_unremovable_orphan_link_is_reported_as_a_survivor(monkeypatch, tmp_path):
    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: set())
    snap = _build_cache(tmp_path, partial_age_s = 5.0)
    blobs = tmp_path / REPO_DIR / "blobs"
    (blobs / (_blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX)).unlink()

    def _unlink(self):
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "unlink", _unlink)
    survivors = xf._clear_unsafe_partials_for_http(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
    )
    assert survivors == {IN_FLIGHT}, survivors
    assert (snap / IN_FLIGHT).is_symlink()


def test_a_process_we_cannot_read_stops_the_unowned_purge_on_a_shared_cache(
    monkeypatch, tmp_path
):
    _build_cache(tmp_path, partial_age_s = 1800.0)
    stranger = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX

    class _Denied(Exception):
        pass

    class _Proc:
        def open_files(self):
            raise _Denied("not yours")

    class _FakePsutil:
        NoSuchProcess = type("NoSuchProcess", (Exception,), {})
        ZombieProcess = type("ZombieProcess", (Exception,), {})

        @staticmethod
        def process_iter():
            return [_Proc()]

    monkeypatch.setitem(sys.modules, "psutil", _FakePsutil)
    monkeypatch.setattr(xf, "_cache_is_private_to_this_user", lambda _cache_dir = None, **_kwargs: False)
    assert xf._partial_paths_with_a_live_writer() == set()
    assert xf._live_writer_walk_was_complete() is False
    assert xf._unowned_partials_safe_to_clear(
        "model", REPO, str(tmp_path), 180.0, None,
    ) is None
    assert (tmp_path / REPO_DIR / "blobs" / stranger).exists()

    monkeypatch.setattr(xf, "_cache_is_private_to_this_user", lambda _cache_dir = None, **_kwargs: True)
    assert xf._unowned_partials_safe_to_clear(
        "model", REPO, str(tmp_path), 180.0, None,
    ) == {stranger}

    class _Gone:
        def open_files(self):
            raise _FakePsutil.NoSuchProcess("gone")

    monkeypatch.setattr(_FakePsutil, "process_iter", staticmethod(lambda: [_Gone()]))
    assert xf._partial_paths_with_a_live_writer() == set()
    assert xf._live_writer_walk_was_complete() is True


def test_the_private_cache_test_is_about_who_can_write_into_it(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir(mode = 0o700)
    if hasattr(os, "geteuid"):
        assert xf._cache_is_private_to_this_user(str(cache)) is True
        os.chmod(cache, 0o777)
        assert xf._cache_is_private_to_this_user(str(cache)) is False, (
            "a world-writable cache is one another user can put a partial in"
        )
        os.chmod(cache, 0o750)
        assert xf._cache_is_private_to_this_user(str(cache)) is True
        # Group-writable can still be private with user-private groups (Fedora, RHEL, umask 002).
        os.chmod(cache, 0o770)
        assert xf._cache_is_private_to_this_user(str(cache)) is (
            xf._group_is_private_to_this_user(os.getegid())
        )
    assert xf._cache_is_private_to_this_user(str(tmp_path / "no-such-cache")) is False


@pytest.mark.skipif(not hasattr(os, "geteuid"), reason = "POSIX permissions only")
def test_a_shared_directory_under_a_private_root_is_still_shared(monkeypatch, tmp_path):
    monkeypatch.setattr(xf, "_group_is_private_to_this_user", lambda _gid: False)
    cache = tmp_path / "cache"
    _build_cache(cache, partial_age_s = 1800.0)
    os.chmod(cache, 0o700)
    repo = cache / REPO_DIR
    blobs = repo / "blobs"
    for directory in (repo, blobs):
        os.chmod(directory, 0o755)
    assert xf._cache_is_private_to_this_user(
        str(cache), repo_type = "model", repo_id = REPO,
    ) is True

    os.chmod(repo, 0o775)
    assert xf._cache_is_private_to_this_user(
        str(cache), repo_type = "model", repo_id = REPO,
    ) is False, "a group-writable repo directory under a private root read as private"

    os.chmod(repo, 0o755)
    os.chmod(blobs, 0o775)
    assert xf._cache_is_private_to_this_user(
        str(cache), repo_type = "model", repo_id = REPO,
    ) is False, "a group-writable blobs directory is where the partials actually go"
    os.chmod(blobs, 0o755)


def test_a_repo_directory_that_cannot_be_read_is_unknown_not_empty(tmp_path):
    """Path.is_dir() may answer False for an unreadable directory, which is not the same as absent."""
    _build_cache(tmp_path, partial_age_s = 5.0)
    repo = tmp_path / REPO_DIR
    os.chmod(repo, 0o000)
    try:
        if os.access(repo, os.R_OK):
            pytest.skip("this user can read a 0o000 directory (root), so the flap cannot be posed")
        with pytest.raises(OSError):
            xf._blobs_dir_is_absent(repo / "blobs")
        assert xf._incomplete_partial_names("model", REPO, str(tmp_path)) is None, (
            "an unreadable repo directory reported as having no partials"
        )
        assert xf._baseline_incomplete_blob_names("model", REPO, str(tmp_path)) is None
    finally:
        os.chmod(repo, 0o755)
    assert xf._blobs_dir_is_absent(repo / "no-such-blobs") is True
    (tmp_path / REPO_DIR / "blobs").rename(tmp_path / REPO_DIR / "blobs-moved")
    assert xf._incomplete_partial_names("model", REPO, str(tmp_path)) == set()


def test_a_baseline_entry_that_cannot_be_inspected_is_unknown(monkeypatch, tmp_path):
    """A name missing from the baseline is credited to our child and unlinked without age or writer guards."""
    _build_cache(tmp_path, partial_age_s = 5.0)
    assert xf._baseline_incomplete_blob_names("model", REPO, cache_dir = str(tmp_path))

    real_is_file = Path.is_file

    def _flaky(self):
        if self.name.endswith(xf.INCOMPLETE_SUFFIX):
            raise OSError("transport endpoint is not connected")
        return real_is_file(self)

    monkeypatch.setattr(Path, "is_file", _flaky)
    assert xf._baseline_incomplete_blob_names("model", REPO, cache_dir = str(tmp_path)) is None


def test_a_siblings_new_partial_is_not_claimed_by_the_stalled_child(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 1800.0)
    blobs = tmp_path / REPO_DIR / "blobs"
    mine = _blob_name("model-00001-of-00002.safetensors") + ".child" + xf.INCOMPLETE_SUFFIX
    theirs = _blob_name("tokenizer.model") + ".sibling" + xf.INCOMPLETE_SUFFIX

    def _open_partial():
        (blobs / mine).write_bytes(b"\xa5" * 256)
        (blobs / theirs).write_bytes(b"\xa5" * 256)

    class _Ctx:
        def Process(self, *, target = None, kwargs = None, daemon = None):
            return _StalledProc(_open_partial)

        def Queue(self):
            return _StalledQueue()

    monkeypatch.setattr(xf, "_CTX", _Ctx())
    monkeypatch.setattr(xf, "_terminate_process_group", lambda proc, grace: None)
    # The child's own table cannot be read -- Windows, and the case the subtraction exists for.
    monkeypatch.setattr(xf, "_child_open_incomplete_blobs", lambda _pid: None)
    monkeypatch.setattr(
        xf, "_partial_paths_with_a_live_writer", lambda: {_held(tmp_path, theirs)}
    )
    params = {"repo_id": REPO, "revision": REV, "cache_dir": str(tmp_path)}
    kind_result, _ = xf._run_download_attempt(
        REPO, kind = "snapshot", params = params, token = None, repo_type = "model",
        disable_xet = False, cancel_event = None, stall_timeout = 0.3, interval = 0.05,
        grace_period = 0.1, on_status = None,
    )
    assert kind_result == "stall"
    assert params.get("_owned_incomplete_blobs") == {mine}, (
        "a partial a live sibling holds open was claimed as this child's"
    )

    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: None)
    params = {"repo_id": REPO, "revision": REV, "cache_dir": str(tmp_path)}
    xf._run_download_attempt(
        REPO, kind = "snapshot", params = params, token = None, repo_type = "model",
        disable_xet = False, cancel_event = None, stall_timeout = 0.3, interval = 0.05,
        grace_period = 0.1, on_status = None,
    )
    assert params.get("_owned_incomplete_blobs") is None


def test_the_walk_completeness_is_per_thread(monkeypatch):
    import threading

    class _Denied(Exception):
        pass

    class _Blind:
        def open_files(self):
            raise _Denied("not yours")

    class _Open:
        def open_files(self):
            return []

    class _FakePsutil:
        NoSuchProcess = type("NoSuchProcess", (Exception,), {})
        ZombieProcess = type("ZombieProcess", (Exception,), {})
        visible = [_Blind()]

        @classmethod
        def process_iter(cls):
            return cls.visible

    monkeypatch.setitem(sys.modules, "psutil", _FakePsutil)
    xf._partial_paths_with_a_live_writer()
    assert xf._live_writer_walk_was_complete() is False

    seen = {}

    def _other_thread():
        _FakePsutil.visible = [_Open()]
        xf._partial_paths_with_a_live_writer()
        seen["theirs"] = xf._live_writer_walk_was_complete()

    thread = threading.Thread(target = _other_thread)
    thread.start()
    thread.join()

    assert seen["theirs"] is True, "the other thread's own walk was complete"
    assert xf._live_writer_walk_was_complete() is False, (
        "another thread's complete walk overwrote this thread's incomplete verdict"
    )


def _confirmation(monkeypatch, *, names, active):
    monkeypatch.setattr(xf, "_incomplete_partial_names", lambda *_a, **_k: names)
    monkeypatch.setattr(xf, "has_active_incomplete_blobs", lambda *_a, **_k: active)
    return xf._no_incomplete_blobs_confirmed("model", "Qwen/Qwen3.5-9B", None)


def test_a_cache_that_cannot_be_read_after_the_clear_does_not_release_the_force(monkeypatch):
    """Unreadable cache must not lift the force: has_active_incomplete_blobs swallows OSError."""
    assert _confirmation(monkeypatch, names = None, active = False) is False


def test_a_confirmed_empty_cache_still_releases_the_force(monkeypatch):
    assert _confirmation(monkeypatch, names = set(), active = False) is True


def test_a_surviving_partial_holds_the_force(monkeypatch):
    assert _confirmation(monkeypatch, names = {"abc.incomplete"}, active = False) is False


def test_a_dangling_snapshot_link_holds_the_force_with_no_partial_to_find(monkeypatch):
    """A broken link has no *.incomplete name, so the name probe alone would release on it."""
    assert _confirmation(monkeypatch, names = set(), active = True) is False


def test_the_release_after_the_scoped_clear_asks_the_confirmation_probe():
    import inspect

    source = inspect.getsource(xf)
    block = source.split("survivors = _clear_unsafe_partials_for_http(", 1)[1]
    block = block.split("forced_clean_redownload = True", 1)[0]
    assert "_no_incomplete_blobs_confirmed(" in block
    assert "not has_active_incomplete_blobs(" not in block, (
        "the release went back to the probe that answers False for an unreadable cache"
    )


def test_a_sibling_that_reopened_our_partials_name_is_not_unlinked(monkeypatch, tmp_path):
    """Older hub's `<etag>.incomplete` may be recreated by a sibling; the name may be theirs."""
    _build_cache(tmp_path, partial_age_s = 5.0)
    mine = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    reopened = tmp_path / REPO_DIR / "blobs" / mine
    monkeypatch.setattr(
        xf, "_partial_paths_with_a_live_writer",
        lambda: {xf._normalized_partial_key(reopened)},
    )

    survivors = xf._clear_unsafe_partials_for_http(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
        owned_incomplete_blobs = {mine},
    )
    assert reopened.exists(), "a sibling's open download was unlinked on a name we used to own"
    assert mine in survivors, "and the survivor has to keep forcing"


def test_our_own_partial_still_goes_when_nobody_holds_it(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 5.0)
    mine = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: set())

    survivors = xf._clear_unsafe_partials_for_http(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
        owned_incomplete_blobs = {mine},
    )
    assert survivors == set()
    assert not (tmp_path / REPO_DIR / "blobs" / mine).exists()


def test_a_partner_scan_that_could_not_read_the_blobs_dir_spares_the_link(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 5.0)
    snapshot = tmp_path / REPO_DIR / "snapshots" / REV
    orphan = snapshot / "orphan.safetensors"
    orphan.symlink_to(tmp_path / REPO_DIR / "blobs" / "deadbeef")

    class _DeniedStat:
        """Stubs only this module's os.stat, since patching the real one breaks pytest."""

        def __getattr__(self, name):
            return getattr(os, name)

        def stat(self, path, *_a, **_k):
            if str(path).endswith(xf.INCOMPLETE_SUFFIX):
                raise PermissionError(13, "denied")
            return os.stat(path)

    monkeypatch.setattr(xf, "os", _DeniedStat())
    assert xf._partial_partners_of(tmp_path / REPO_DIR / "blobs" / "deadbeef") is None
    assert xf._broken_link_has_active_partner(orphan, active_grace = 180.0) is True


def test_a_partner_that_is_honestly_absent_is_still_absent(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 5.0)
    assert xf._partial_partners_of(tmp_path / REPO_DIR / "blobs" / "deadbeef") == []


def test_a_blobs_dir_that_cannot_be_listed_is_unknown_not_partnerless(tmp_path):
    """Path.glob swallows directory read errors and returns an empty list."""
    _build_cache(tmp_path, partial_age_s = 5.0)
    blobs = tmp_path / REPO_DIR / "blobs"
    target = blobs / _blob_name(IN_FLIGHT)
    mode = blobs.stat().st_mode
    os.chmod(blobs, 0o111)
    try:
        if os.access(blobs, os.R_OK):
            pytest.skip("this user can list a 0o111 directory (root), so the flap cannot be posed")
        assert xf._partial_partners_of(target) is None
    finally:
        os.chmod(blobs, mode)


def test_a_reopened_owned_name_is_spared_when_the_walk_cannot_see_every_writer(
    monkeypatch, tmp_path,
):
    _build_cache(tmp_path, partial_age_s = 5.0)
    mine = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: set())
    monkeypatch.setattr(xf, "_live_writer_walk_was_complete", lambda: False)
    monkeypatch.setattr(xf, "_cache_is_private_to_this_user", lambda *a, **k: False)

    xf._clear_partials(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
        owned_incomplete_blobs = {mine}, owned_names_may_be_reopened = True,
    )
    assert mine in _partials(tmp_path), "a name another process may hold must not be unlinked"


def test_a_sibling_container_on_a_shared_volume_keeps_its_reopened_name(monkeypatch, tmp_path):
    """Privacy checks UIDs only, so a sibling container with our UID is invisible, not empty."""
    _build_cache(tmp_path, partial_age_s = 5.0)
    mine = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: set())
    monkeypatch.setattr(xf, "_live_writer_walk_was_complete", lambda: False)
    monkeypatch.setattr(xf, "_live_writer_walk_missed_our_own_uid", lambda: False)
    monkeypatch.setattr(xf, "_cache_is_private_to_this_user", lambda *a, **k: True)
    monkeypatch.setattr(xf, "_process_walk_sees_every_writer", lambda cache_dir = None: False)

    xf._clear_partials(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
        owned_incomplete_blobs = {mine}, owned_names_may_be_reopened = True,
    )
    assert mine in _partials(tmp_path), (
        "a volume shared with another namespace is not answered by file ownership"
    )

    monkeypatch.setattr(xf, "_process_walk_sees_every_writer", lambda cache_dir = None: True)
    xf._clear_partials(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
        owned_incomplete_blobs = {mine}, owned_names_may_be_reopened = True,
    )
    assert mine not in _partials(tmp_path), "an ordinary private cache still clears"


def test_the_stalled_child_is_killed_before_the_live_writer_walk(monkeypatch, tmp_path):
    """The stalled child holds its partial open, so kill it before the live-writer walk (issue 9094)."""
    _build_cache(tmp_path, partial_age_s = 1800.0)
    blobs = tmp_path / REPO_DIR / "blobs"
    child_partial = _blob_name("model-00001-of-00002.safetensors") + ".child" + xf.INCOMPLETE_SUFFIX
    order = []

    def _open_partial():
        (blobs / child_partial).write_bytes(b"\xa5" * 256)

    class _Ctx:
        def Process(self, *, target = None, kwargs = None, daemon = None):
            return _StalledProc(_open_partial)

        def Queue(self):
            return _StalledQueue()

    def _walk():
        order.append("walk")
        return {_held(tmp_path, child_partial)} if "kill" not in order else set()

    monkeypatch.setattr(xf, "_CTX", _Ctx())
    monkeypatch.setattr(xf, "_child_open_incomplete_blobs", lambda pid: None)
    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", _walk)
    monkeypatch.setattr(xf, "_terminate_process_group", lambda proc, grace: order.append("kill"))
    params = {"repo_id": REPO, "revision": REV, "cache_dir": str(tmp_path)}
    kind_result, _ = xf._run_download_attempt(
        REPO, kind = "snapshot", params = params, token = None, repo_type = "model",
        disable_xet = False, cancel_event = None, stall_timeout = 0.3, interval = 0.05,
        grace_period = 0.1, on_status = None,
    )
    assert kind_result == "stall"
    assert order[:2] == ["kill", "walk"], f"the walk must follow the kill, got {order}"
    assert params.get("_owned_incomplete_blobs") == {child_partial}


def test_a_process_of_our_own_that_nothing_can_describe_raises_the_age_bar(
    monkeypatch, tmp_path,
):
    """An undescribable process of ours may hold the partial, so the age bar is raised (issue 9094)."""
    _build_cache(tmp_path, partial_age_s = 200.0)
    partial = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX

    class _Denied(Exception):
        pass

    class _Proc:
        pid = 4242
        uid = None

        def open_files(self):
            raise _Denied("non-dumpable")

        def uids(self):
            return type("U", (), {"effective": self.uid})()

    ours = _Proc()
    ours.uid = os.geteuid() if hasattr(os, "geteuid") else 0
    theirs = _Proc()
    theirs.uid = -1

    class _FakePsutil:
        NoSuchProcess = type("NoSuchProcess", (Exception,), {})
        ZombieProcess = type("ZombieProcess", (Exception,), {})
        procs = [ours]

        @staticmethod
        def process_iter():
            return _FakePsutil.procs

    monkeypatch.setitem(sys.modules, "psutil", _FakePsutil)
    monkeypatch.setattr(xf, "_proc_fd_partial_paths", lambda pid: None)
    monkeypatch.setattr(xf, "_cache_is_private_to_this_user", lambda *a, **k: True)

    assert xf._unowned_partials_safe_to_clear("model", REPO, str(tmp_path), 180.0, None) == set()
    assert xf._live_writer_walk_missed_our_own_uid() is True

    blobs = tmp_path / REPO_DIR / "blobs"
    old = time.time() - 4000.0
    os.utime(blobs / partial, (old, old))
    assert xf._unowned_partials_safe_to_clear(
        "model", REPO, str(tmp_path), 180.0, None,
    ) == {partial}

    if hasattr(os, "geteuid"):
        _FakePsutil.procs = [theirs]
        fresh = time.time() - 200.0
        os.utime(blobs / partial, (fresh, fresh))
        assert xf._unowned_partials_safe_to_clear(
            "model", REPO, str(tmp_path), 180.0, None,
        ) == {partial}
    else:
        assert xf._process_may_be_this_user(theirs, _FakePsutil) is True

    _FakePsutil.procs = [ours]
    fresh = time.time() - 200.0
    os.utime(blobs / partial, (fresh, fresh))
    monkeypatch.setattr(xf, "_proc_fd_partial_paths", lambda pid: set())
    assert xf._unowned_partials_safe_to_clear(
        "model", REPO, str(tmp_path), 180.0, None,
    ) == {partial}
    assert xf._live_writer_walk_missed_our_own_uid() is False


def test_the_studio_path_forces_when_a_writer_we_cannot_describe_could_hold_the_legacy_name(
    monkeypatch, tmp_path,
):
    """Hub 0.36's `<etag>.incomplete` can be recreated by a same-uid sibling; nonce names cannot."""
    snap = _build_cache(tmp_path, partial_age_s = 20.0)
    legacy = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: set())
    monkeypatch.setattr(xf, "_live_writer_walk_was_complete", lambda: False)
    monkeypatch.setattr(xf, "_live_writer_walk_missed_our_own_uid", lambda: True)
    monkeypatch.setattr(xf, "_cache_is_private_to_this_user", lambda *a, **k: True)

    survivors = xf._clear_unsafe_partials_for_http(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
        owned_incomplete_blobs = {legacy},
    )
    assert survivors == {legacy}, "a name that sibling could have reopened must survive"

    (tmp_path / REPO_DIR / "blobs" / legacy).unlink()
    nonce = _blob_name(IN_FLIGHT) + ".a1b2c3d4" + xf.INCOMPLETE_SUFFIX
    (tmp_path / REPO_DIR / "blobs" / nonce).write_bytes(b"\xa5" * 512)
    assert xf._clear_unsafe_partials_for_http(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
        owned_incomplete_blobs = {nonce},
    ) == set()
    assert snap.exists()


def test_a_link_whose_partial_was_kept_is_kept_too(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 1800.0)
    blobs = tmp_path / REPO_DIR / "blobs"
    partial = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    old_snapshot = tmp_path / REPO_DIR / "snapshots" / ("c" * 40)
    old_snapshot.mkdir(parents = True)
    link = old_snapshot / IN_FLIGHT
    link.symlink_to(os.path.relpath(blobs / _blob_name(IN_FLIGHT), old_snapshot))

    monkeypatch.setattr(
        xf, "_partial_paths_with_a_live_writer", lambda: {_held(tmp_path, partial)},
    )
    monkeypatch.setattr(xf, "_live_writer_walk_was_complete", lambda: True)
    monkeypatch.setattr(xf, "_live_writer_walk_missed_our_own_uid", lambda: False)

    xf._clear_partials(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
        owned_incomplete_blobs = {partial}, ownership_is_an_earlier_scan = True,
    )
    assert (blobs / partial).exists(), "the writer recheck must spare the blob"
    assert link.is_symlink(), "and the link to it must not be swept while the partial is there"


def test_a_link_whose_partial_really_went_is_still_cleared(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 1800.0)
    blobs = tmp_path / REPO_DIR / "blobs"
    partial = _blob_name(IN_FLIGHT) + xf.INCOMPLETE_SUFFIX
    old_snapshot = tmp_path / REPO_DIR / "snapshots" / ("c" * 40)
    old_snapshot.mkdir(parents = True)
    link = old_snapshot / IN_FLIGHT
    link.symlink_to(os.path.relpath(blobs / _blob_name(IN_FLIGHT), old_snapshot))

    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: set())
    monkeypatch.setattr(xf, "_live_writer_walk_was_complete", lambda: True)
    monkeypatch.setattr(xf, "_live_writer_walk_missed_our_own_uid", lambda: False)

    xf._clear_partials(
        "model", REPO, cache_dir = str(tmp_path), active_grace = 180.0,
        owned_incomplete_blobs = {partial}, ownership_is_an_earlier_scan = True,
    )
    assert not (blobs / partial).exists(), "nobody holds it, so it goes"
    assert not link.is_symlink(), "and its dangling link goes with it"


def test_a_snapshot_claims_nothing_when_a_process_of_ours_cannot_be_described(
    monkeypatch, tmp_path,
):
    _build_cache(tmp_path, partial_age_s = 1800.0)
    blobs = tmp_path / REPO_DIR / "blobs"
    sibling = _blob_name("model-00001-of-00002.safetensors") + ".sibling" + xf.INCOMPLETE_SUFFIX

    def _open_partial():
        (blobs / sibling).write_bytes(b"\xa5" * 256)

    class _Ctx:
        def Process(self, *, target = None, kwargs = None, daemon = None):
            return _StalledProc(_open_partial)

        def Queue(self):
            return _StalledQueue()

    monkeypatch.setattr(xf, "_CTX", _Ctx())
    monkeypatch.setattr(xf, "_terminate_process_group", lambda proc, grace: None)
    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: set())
    monkeypatch.setattr(xf, "_live_writer_walk_was_complete", lambda: False)
    monkeypatch.setattr(xf, "_live_writer_walk_missed_our_own_uid", lambda: True)
    monkeypatch.setattr(xf, "_cache_is_private_to_this_user", lambda *a, **k: True)

    params = {"repo_id": REPO, "revision": REV, "cache_dir": str(tmp_path)}
    kind_result, _ = xf._run_download_attempt(
        REPO, kind = "snapshot", params = params, token = None, repo_type = "model",
        disable_xet = False, cancel_event = None, stall_timeout = 0.3, interval = 0.05,
        grace_period = 0.1, on_status = None,
    )
    assert kind_result == "stall"
    assert params.get("_owned_incomplete_blobs") is None, (
        "a partial we cannot prove is ours must not be claimed"
    )
    assert (blobs / sibling).exists()


def test_an_unreadable_cache_at_the_transition_forces_rather_than_resuming(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 20.0)
    monkeypatch.setattr(xf, "_partial_paths_with_a_live_writer", lambda: set())
    monkeypatch.setattr(xf, "_live_writer_walk_was_complete", lambda: True)
    monkeypatch.setattr(xf, "_live_writer_walk_missed_our_own_uid", lambda: False)
    monkeypatch.setattr(xf, "has_active_incomplete_blobs", lambda *a, **k: False)
    monkeypatch.setattr(xf, "_incomplete_partial_names", lambda *a, **k: None)

    attempt = _run_ladder(monkeypatch, tmp_path, owned = None)
    assert _http_force(attempt) is True, (
        "a cache that cannot be read is not a cache that is clean"
    )


def test_a_cache_confirmed_clean_still_skips_the_clearance(monkeypatch, tmp_path):
    _build_cache(tmp_path, partial_age_s = 20.0)
    for name in _partials(tmp_path):
        (tmp_path / REPO_DIR / "blobs" / name).unlink()
    called: list = []
    monkeypatch.setattr(
        xf, "_clear_unsafe_partials_for_http",
        lambda *a, **k: called.append(a) or set(),
    )
    attempt = _run_ladder(monkeypatch, tmp_path, owned = None)
    assert called == [], "a confirmed-clean cache needs no clearance pass"
    assert _http_force(attempt) is False


class _NoMarkers:

    _SIMULATED = frozenset({
        "/.dockerenv", "/run/.containerenv", "/run/systemd/container", "/run/host",
        "/proc/vz", "/proc/bc",
    })

    @classmethod
    def exists(cls, path):
        if path in cls._SIMULATED:
            return False
        return os.path.exists(path)

    @classmethod
    def isdir(cls, path):
        if path in cls._SIMULATED:
            return False
        return os.path.isdir(path)

    def __getattr__(self, name):
        return getattr(os.path, name)


def test_an_init_based_container_is_not_read_as_the_host(monkeypatch, tmp_path):
    """systemd-nspawn runs systemd as PID 1 in /init.scope, so PID 1's name does not prove a host."""
    if os.name == "nt" or not os.path.isdir("/proc"):
        pytest.skip("POSIX containers only")

    proc_text = {"/proc/1/cgroup": "0::/init.scope\n", "/proc/1/comm": "systemd\n"}
    monkeypatch.setattr(xf, "_read_proc_text", lambda path: proc_text.get(path))

    present: set = set()
    # Gate paths read only `present`, since the runner's /.dockerenv would fail the host arm.
    simulated = frozenset({
        "/.dockerenv", "/run/.containerenv", "/run/systemd/container", "/run/host",
        "/proc/vz", "/proc/bc",
    })

    class _WithMarkers:
        """Patches only this module's os lookups, since pytest stats the files it reports on."""

        class path:
            @staticmethod
            def exists(path):
                if path in simulated:
                    return path in present
                return os.path.exists(path)

            @staticmethod
            def isdir(path):
                if path in simulated:
                    return path in present
                return os.path.isdir(path)

        def __getattr__(self, name):
            return getattr(os, name)

    monkeypatch.setattr(xf, "os", _WithMarkers())

    assert xf._running_in_a_container() is False, "an ordinary systemd host is not a container"

    for marker in ("/run/systemd/container", "/run/host"):
        present.clear()
        present.add(marker)
        assert xf._running_in_a_container() is True, f"{marker} names an init-based container"

    present.clear()
    present.add("/run/systemd/container")
    monkeypatch.setattr(xf, "hf_cache_root", lambda cache_dir = None: Path("/cache"))
    monkeypatch.setattr(
        xf, "_read_proc_text",
        lambda path: proc_text.get(path) if path in proc_text else
        "36 25 0:32 / / rw - overlay overlay rw\n41 36 8:1 /srv /cache rw - ext4 /dev/sda1 rw",
    )
    assert xf._process_walk_sees_every_writer(str(tmp_path)) is False


def test_a_root_cgroup_under_a_non_systemd_init_is_still_the_host(monkeypatch, tmp_path):
    if os.name == "nt" or not os.path.isdir("/proc"):
        pytest.skip("POSIX containers only")

    proc_text = {"/proc/1/cgroup": "0::/\n", "/proc/1/comm": "openrc-init\n"}
    monkeypatch.setattr(xf, "_read_proc_text", lambda path: proc_text.get(path))

    links = {"/proc/1/ns/cgroup": "cgroup:[4026531835]"}

    class _NoMarkerOs:
        path = _NoMarkers()

        @staticmethod
        def readlink(path):
            return links[path]

        def __getattr__(self, name):
            return getattr(os, name)

    monkeypatch.setattr(xf, "os", _NoMarkerOs())
    assert xf._running_in_a_container() is False, "a non-systemd host is not a container"

    proc_text["/proc/1/comm"] = "python3\n"
    assert xf._running_in_a_container() is True

    proc_text["/proc/1/comm"] = "openrc-init\n"
    links["/proc/1/ns/cgroup"] = "cgroup:[4026533112]"
    assert xf._running_in_a_container() is True

    links.clear()

    class _DeniedLink(_NoMarkerOs):
        @staticmethod
        def readlink(path):
            raise PermissionError(path)

    monkeypatch.setattr(xf, "os", _DeniedLink())
    assert xf._running_in_a_container() is True
