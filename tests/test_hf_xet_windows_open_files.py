# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""psutil < 8 open_files() can hang on Windows, so the watchdog and live-writer walk skip it."""

import os
import queue
import subprocess
import sys
import threading
import time
import types

import pytest

from unsloth_zoo_downloads import hf_xet_fallback as xf


def _fake_psutil(version, calls):
    class _Proc:
        def __init__(self, pid = 0):
            self.pid = pid

        def open_files(self):
            calls.append(self.pid)
            return [types.SimpleNamespace(path = "/c/blobs/abc" + xf.INCOMPLETE_SUFFIX)]

    mod = types.ModuleType("psutil")
    mod.version_info = version
    mod.Process = _Proc
    mod.process_iter = lambda: iter([_Proc(7)])
    mod.NoSuchProcess = mod.ZombieProcess = LookupError
    return mod


@pytest.mark.parametrize(
    "platform, version, probed",
    [("win32", (7, 2, 2), False), ("win32", (8, 0, 0), True), ("linux", (7, 2, 2), True), ("darwin", (7, 2, 2), True)],
)
def test_open_files_is_only_used_where_it_cannot_hang(monkeypatch, platform, version, probed):
    calls = []
    monkeypatch.setitem(sys.modules, "psutil", _fake_psutil(version, calls))
    monkeypatch.setattr(xf.sys, "platform", platform)

    owned = xf._child_open_incomplete_blobs(42)
    writers = xf._partial_paths_with_a_live_writer()

    if probed:
        assert owned == {"abc" + xf.INCOMPLETE_SUFFIX}
        assert writers is not None and len(writers) == 1
        assert calls == [42, 7]
    else:
        assert owned is None and writers is None
        assert calls == []


def test_watchdog_still_stalls_a_frozen_partial_without_open_files(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setitem(sys.modules, "psutil", _fake_psutil((7, 2, 2), calls))
    monkeypatch.setattr(xf.sys, "platform", "win32")
    monkeypatch.setattr(xf, "_windows_pids_using", lambda path: None)  # a drive that cannot say
    blobs = tmp_path / "models--ztest--win" / "blobs"
    blobs.mkdir(parents = True)
    (blobs / "frozen.incomplete").write_bytes(b"\0" * 4096)

    stalls = []
    stop = xf.start_watchdog(
        repo_ids = ["ztest/win"], cache_dir = str(tmp_path), on_stall = stalls.append, interval = 0.05,
        stall_timeout = 0.3, watch_new_partials_only = True, child_pid = 4242,
    )
    try:
        deadline = time.monotonic() + 5
        while not stalls and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        stop.set()
    assert stalls, "the repo-wide fallback never fired on a frozen partial"
    assert calls == []


@pytest.mark.parametrize("users, stalls_expected", [({"mine": {4242}, "sibling": {99}}, True), ({"mine": {99}, "sibling": {4242}}, False)])
def test_windows_watchdog_follows_the_partial_its_child_holds(monkeypatch, tmp_path, users, stalls_expected):
    monkeypatch.setitem(sys.modules, "psutil", _fake_psutil((7, 2, 2), []))
    monkeypatch.setattr(xf.sys, "platform", "win32")
    monkeypatch.setattr(xf, "_windows_pids_using", lambda path: users[os.path.basename(path).split(".")[0]])
    blobs = tmp_path / "models--ztest--win" / "blobs"
    blobs.mkdir(parents = True)
    (blobs / "mine.incomplete").write_bytes(b"\0" * 4096)
    done = threading.Event()

    def grow():
        with open(blobs / "sibling.incomplete", "ab") as out:
            while not done.wait(0.03):
                out.write(b"\1" * 4096)
                out.flush()

    grower = threading.Thread(target = grow, daemon = True)
    grower.start()
    stalls = []
    stop = xf.start_watchdog(
        repo_ids = ["ztest/win"], cache_dir = str(tmp_path), on_stall = stalls.append, interval = 0.05,
        stall_timeout = 0.8, watch_new_partials_only = True, child_pid = 4242,
    )
    try:
        deadline = time.monotonic() + (8 if stalls_expected else 2)
        while not stalls and time.monotonic() < deadline:
            time.sleep(0.05)
    finally:
        stop.set()
        done.set()
        grower.join()
    assert bool(stalls) is stalls_expected


def _partials(monkeypatch, tmp_path, users):
    monkeypatch.setitem(sys.modules, "psutil", _fake_psutil((7, 2, 2), []))
    monkeypatch.setattr(xf.sys, "platform", "win32")
    monkeypatch.setattr(xf, "_windows_pids_using", lambda path: set(users[os.path.basename(path).split(".")[0]]))
    blobs = tmp_path / "models--ztest--win" / "blobs"
    blobs.mkdir(parents = True)
    for name in users:
        (blobs / f"{name}.incomplete").write_bytes(b"\1" * 4096)
    sizes = {}
    return blobs, lambda: xf._child_open_repo_partials(4242, "model", ["ztest/win"], str(tmp_path), sizes)


@pytest.mark.parametrize("users", [set(), {99}], ids = ["opened only for single writes", "held by an unknown process"])
def test_windows_growth_that_nobody_of_ours_explains_is_unknown_not_empty(monkeypatch, tmp_path, users):
    blobs, ask = _partials(monkeypatch, tmp_path, {"a": users})
    ask()
    assert ask() == set(), "nothing grew: an empty answer is an answer"
    with open(blobs / "a.incomplete", "ab") as out:
        out.write(b"\1" * 4096)
    assert ask() is None
    assert ask() == set()


def test_windows_growth_of_a_sibling_hides_nothing_while_ours_is_named(monkeypatch, tmp_path):
    blobs, ask = _partials(monkeypatch, tmp_path, {"mine": {4242}, "sibling": {99}})
    ask()
    with open(blobs / "sibling.incomplete", "ab") as out:
        out.write(b"\1" * 4096)
    assert ask() == {"mine.incomplete"}


def test_windows_lock_waiter_survives_a_sibling_that_grows_and_then_buffers(monkeypatch, tmp_path):
    blobs, _ = _partials(monkeypatch, tmp_path, {"sibling": {99}})
    monkeypatch.setattr(xf, "_started_by", lambda pid, ancestor: False)
    monkeypatch.setattr(xf, "_child_rss", lambda pid: 100 * 1024 * 1024)
    stalls = []
    stop = xf.start_watchdog(
        repo_ids = ["ztest/win"], cache_dir = str(tmp_path), on_stall = stalls.append, interval = 0.05,
        stall_timeout = 5.0, connect_timeout = 0.4, watch_new_partials_only = True, child_pid = os.getpid(),
    )
    try:
        for _ in range(5):
            with open(blobs / "sibling.incomplete", "ab") as out:
                out.write(b"\1" * 4096)
            time.sleep(0.08)
        time.sleep(1.5)
        assert stalls == []
    finally:
        stop.set()


@pytest.mark.parametrize("users, kept", [({99}, True), (set(), False)], ids = ["reopened by a sibling", "free"])
def test_windows_purge_asks_again_before_it_removes_a_reopened_partial(monkeypatch, tmp_path, users, kept):
    blobs, _ = _partials(monkeypatch, tmp_path, {"a": users})
    monkeypatch.setattr(xf, "_cache_is_private_to_this_user", lambda *a, **k: True)
    monkeypatch.setattr(xf, "_process_walk_sees_every_writer", lambda *a: True)
    xf._clear_partials(
        "model", "ztest/win", cache_dir = str(tmp_path), owned_incomplete_blobs = {"a.incomplete"},
        owned_names_may_be_reopened = True,
    )
    assert (blobs / "a.incomplete").exists() is kept


def test_windows_accepts_a_process_that_our_child_started(monkeypatch, tmp_path):
    _, ask = _partials(monkeypatch, tmp_path, {"mine": {77}, "sibling": {99}})
    monkeypatch.setattr(xf, "_started_by", lambda pid, ancestor: (pid, ancestor) == (77, 4242))
    assert ask() == {"mine.incomplete"}


def test_started_by_follows_the_real_process_tree():
    pytest.importorskip("psutil")
    code = (
        "import subprocess, sys; p = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'], "
        "stdin = subprocess.PIPE); print(p.pid, flush = True); sys.stdin.read(); p.communicate(b'')"
    )
    child = subprocess.Popen([sys.executable, "-c", code], stdin = subprocess.PIPE, stdout = subprocess.PIPE, text = True)
    try:
        grandchild = int(child.stdout.readline())
        assert xf._started_by(grandchild, child.pid)
        assert not xf._started_by(os.getpid(), child.pid)
    finally:
        child.communicate("")


@pytest.mark.skipif(sys.platform != "win32", reason = "asks Windows itself")
def test_windows_names_the_process_that_holds_a_partial(tmp_path):
    held, free = tmp_path / "held.incomplete", tmp_path / "free.incomplete"
    held.write_bytes(b"1")
    free.write_bytes(b"1")
    code = "import sys; f = open(sys.argv[1], 'r+b'); print(__import__('os').getpid(), flush = True); sys.stdin.read()"
    child = subprocess.Popen(
        [sys.executable, "-c", code, str(held)], stdin = subprocess.PIPE, stdout = subprocess.PIPE, text = True
    )
    try:
        pid = int(child.stdout.readline())
        assert pid in xf._windows_pids_using(str(held))
        assert pid not in xf._windows_pids_using(str(free))
        assert xf._windows_pids_using(str(tmp_path / "gone.incomplete")) == set()
    finally:
        child.communicate("")
    assert pid not in xf._windows_pids_using(str(held))


@pytest.mark.skipif(sys.platform != "win32", reason = "asks Windows itself")
def test_asking_windows_never_blocks_the_rename_that_ends_a_download(tmp_path):
    partial = tmp_path / "a.incomplete"
    partial.write_bytes(b"1")
    done = threading.Event()
    asked = []

    def ask():
        while not done.is_set():
            asked.append(xf._windows_pids_using(str(partial)))

    asker = threading.Thread(target = ask, daemon = True)
    asker.start()
    try:
        for i in range(300):
            final = tmp_path / f"blob{i}"
            if i % 2:
                final.write_bytes(b"old")  # a forced download replaces its blob
            with open(partial, "wb") as out:
                out.write(b"%d" % i)
                before, deadline = len(asked), time.monotonic() + 10
                while len(asked) < before + 2 and time.monotonic() < deadline:
                    time.sleep(0)  # at least one question falls into this download
            os.replace(partial, final)
            assert final.read_bytes() == b"%d" % i
    finally:
        done.set()
        asker.join()
    seen = sum(pids is not None and os.getpid() in pids for pids in asked)
    assert seen >= 300, f"{seen} of {len(asked)} answers named this process, {asked.count(None)} were no answer"


@pytest.mark.parametrize("holder, claimed", [("another", None), ("ours", {"new.incomplete"})], ids = ["a living sibling", "our child"])
def test_windows_purge_after_a_stall_spares_a_partial_of_a_living_sibling(monkeypatch, tmp_path, holder, claimed):
    blobs = tmp_path / "models--ztest--win" / "blobs"
    blobs.mkdir(parents = True)

    class _Proc:
        pid, exitcode = os.getpid(), None  # a live one: the clock skips an ended child

        def start(self):
            (blobs / "new.incomplete").write_bytes(b"\1" * 4096)

        def is_alive(self):
            return True

        def join(self, timeout = None):
            pass

    class _Queue:
        def get(self, timeout = None):
            time.sleep(min(timeout or 0, 0.05))
            raise queue.Empty

        def cancel_join_thread(self):
            pass

        def close(self):
            pass

    monkeypatch.setitem(sys.modules, "psutil", _fake_psutil((7, 2, 2), []))
    monkeypatch.setattr(xf.sys, "platform", "win32")
    monkeypatch.setattr(xf, "_windows_pids_using", lambda path: {os.getpid() if holder == "ours" else 99})
    monkeypatch.setattr(xf, "_CTX", types.SimpleNamespace(Process = lambda **_: _Proc(), Queue = _Queue))
    monkeypatch.setattr(xf, "_terminate_process_group", lambda proc, grace: None)
    real = xf.start_watchdog
    monkeypatch.setattr(xf, "start_watchdog", lambda **kw: real(**{**kw, "connect_timeout": 0.3, "watch_connect": True}))
    monkeypatch.setattr(xf, "PEER_SUPPRESSION_CEILING", 0.3)
    params = {"repo_id": "ztest/win", "filename": "a", "cache_dir": str(tmp_path)}
    result, _ = xf._run_download_attempt(
        "ztest/win", kind = "file", params = params, token = None, repo_type = "model", disable_xet = False,
        cancel_event = None, stall_timeout = 0.3, interval = 0.05, grace_period = 0.1, on_status = None,
    )
    assert result == "stall"
    assert params.get("_owned_incomplete_blobs") == claimed
