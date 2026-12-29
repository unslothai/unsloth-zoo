# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A save removes bundles nobody has used for a long time, and nothing else."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import stat
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

_COMPILE_CACHE_PATH = Path(__file__).resolve().parents[1] / "unsloth_zoo" / "compile_cache.py"
_DAY = 24 * 60 * 60
_CURRENT = "c" * 32


def _load_module():
    spec = importlib.util.spec_from_file_location("zoo_compile_cache_cleanup_under_test", _COMPILE_CACHE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / "mega"
    folder.mkdir(mode = 0o700)
    return folder


@pytest.fixture
def cache(monkeypatch, tmp_path, root):
    module = _load_module()
    if os.name == "posix":
        # A CI temp root may be group-writable, which would make every test path untrusted.
        ambient, real_lstat = {str(p) for p in tmp_path.parents}, os.lstat

        def lstat(path, *args, **kwargs):
            real = real_lstat(path, *args, **kwargs)
            if os.path.abspath(os.fspath(path)) not in ambient:
                return real
            return os.stat_result((stat.S_IFDIR | 0o700, *real[1:]))

        monkeypatch.setattr(os, "lstat", lstat)
    compiler = types.SimpleNamespace(
        load_cache_artifacts = lambda bundle: {},
        save_cache_artifacts = lambda: (b"new bundle", {}),
    )
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(compiler = compiler))
    monkeypatch.setenv("UNSLOTH_MEGA_CACHE", "1")
    monkeypatch.setenv("UNSLOTH_MEGA_CACHE_DIR", str(root))
    monkeypatch.setattr(module, "_bundle_key", lambda: _CURRENT)
    monkeypatch.setattr(module, "_environment_fingerprint", lambda: {})
    monkeypatch.setattr(module.atexit, "register", lambda function: None)
    monkeypatch.delenv("UNSLOTH_MEGA_CACHE_CLEANUP", raising = False)
    # No call can set a ctime back, so the seeded age is the mtime alone; test_real_times_* use the real rule.
    module.real_last_use = getattr(module, "_last_use", None)
    monkeypatch.setattr(module, "_last_use", lambda info: info.st_mtime, raising = False)
    module._STATE.update(armed = True, loaded_key = _CURRENT)
    return module


_BUNDLE = "megacache-0123456789abcdef.bin"


def _seed(root, name, days, size = 10):
    folder = root / name
    folder.mkdir(mode = 0o700)
    data = b"x" * size
    (folder / _BUNDLE).write_bytes(data)
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"bundle": _BUNDLE, "sha256": hashlib.sha256(data).hexdigest()}))
    (folder / ".lock").touch(mode = 0o600)
    for file in folder.iterdir():
        file.chmod(0o600)
        _age(file, days)
    _age(folder, days)
    return folder


def _emptied(folder):
    # The folder and its lock file stay; some filelock versions remove the lock file on release.
    return folder.is_dir() and {p.name for p in folder.iterdir()} <= {".lock"}


def _age(path, days):
    then = time.time() - days * _DAY
    os.utime(path, (then, then))


def test_a_save_removes_only_folders_unused_for_a_month(cache, root):
    old, older, recent = _seed(root, "a" * 32, 31), _seed(root, "b" * 32, 400), _seed(root, "d" * 32, 29)
    assert cache.megacache_save() is True
    assert _emptied(old) and _emptied(older)
    assert (recent / "manifest.json").exists() and (recent / _BUNDLE).exists()
    assert (root / _CURRENT / "manifest.json").exists()


def test_without_a_save_nothing_is_removed(cache, root, monkeypatch):
    old = _seed(root, "a" * 32, 400)
    _load_module()
    assert cache.megacache_load("llama") is False
    monkeypatch.setattr(sys.modules["torch"].compiler, "save_cache_artifacts", lambda: None)
    assert cache.megacache_save() is False
    assert (old / _BUNDLE).exists()


def test_a_load_hit_keeps_the_folder_for_another_month(cache, root):
    used = _seed(root, _CURRENT, 400)
    assert cache.megacache_load("llama") is True
    assert time.time() - (used / "manifest.json").stat().st_mtime < _DAY
    cache._STATE["loaded_key"] = "e" * 32
    assert cache.megacache_save() is True
    assert (used / _BUNDLE).exists()


def test_a_read_only_cache_still_loads(cache, root, monkeypatch):
    _seed(root, _CURRENT, 5)

    def refuse(*args, **kwargs):
        raise OSError(30, "Read-only file system")

    monkeypatch.setattr(cache.os, "utime", refuse)
    assert cache.megacache_load("llama") is True


def test_many_large_recent_folders_all_stay(cache, root):
    # No size limit: another environment sharing this cache may still use each of them.
    folders = [_seed(root, f"{index:032x}", 29, size = 1 << 20) for index in range(30)]
    assert cache.megacache_save() is True
    assert all((folder / _BUNDLE).exists() for folder in folders)


def test_an_old_key_that_is_about_to_be_loaded_stays(cache, root, monkeypatch):
    # A second model joins: the first key is saved, then the bundle of both models is looked up.
    both = _seed(root, "a" * 32, 400)
    cache._STATE.update(model_keys = [], loaded_model_keys = [])
    monkeypatch.setattr(cache, "_recorded_identities", lambda: {"graph"})
    monkeypatch.setattr(cache, "_bundle_key", lambda: "a" * 32)
    assert cache.megacache_load("llama") is True
    assert (root / _CURRENT / "manifest.json").exists() and (both / _BUNDLE).exists()


@pytest.mark.parametrize("value, removed", (("0", False), ("off", False), ("1", True), ("", True)))
def test_the_clean_up_can_be_switched_off(cache, root, monkeypatch, value, removed):
    old = _seed(root, "a" * 32, 400)
    monkeypatch.setenv("UNSLOTH_MEGA_CACHE_CLEANUP", value)
    assert cache.megacache_save() is True
    assert _emptied(old) is removed


@pytest.mark.parametrize("newest", ("st_mtime", "st_atime", "st_ctime"))
def test_real_times_the_latest_of_the_three_counts(cache, newest):
    times = {"st_mtime": 1.0, "st_atime": 2.0, "st_ctime": 3.0, newest: 9.0}
    assert cache.real_last_use(types.SimpleNamespace(**times)) == 9.0


def test_real_times_a_restored_backup_stays_until_it_is_unused(cache, root, monkeypatch):
    # Restoring keeps the old mtime and atime; the ctime (on Windows the creation time) is new.
    monkeypatch.setattr(cache, "_last_use", cache.real_last_use)
    restored = _seed(root, "a" * 32, 400)
    assert cache.megacache_save() is True
    assert (restored / _BUNDLE).exists()
    monkeypatch.setattr(cache, "_UNUSED_SECONDS", 1)
    time.sleep(2.5)
    monkeypatch.setattr(sys.modules["torch"].compiler, "save_cache_artifacts", lambda: (b"newer bundle", {}))
    assert cache.megacache_save() is True
    assert _emptied(restored)


def test_a_time_in_the_future_stays(cache, root):
    folder = _seed(root, "a" * 32, -400)
    assert cache.megacache_save() is True
    assert (folder / _BUNDLE).exists()


@pytest.mark.parametrize("name", ("notes", "A" * 32, "a" * 31, "a" * 33, "a" * 32 + ".bak"))
def test_other_names_stay(cache, root, name):
    folder = _seed(root, name, 400)
    control = _seed(root, "b" * 32, 400)
    assert cache.megacache_save() is True
    assert len(list(folder.iterdir())) == 3 and _emptied(control)


@pytest.mark.parametrize("extra", ("mine.txt", "manifest.json.bak", "megacache-notes.bin", "megacache-dir/"))
def test_a_key_folder_with_anything_else_in_it_stays_whole(cache, root, extra):
    folder, control = _seed(root, "a" * 32, 400), _seed(root, "b" * 32, 400)
    if extra.endswith("/"):
        (folder / extra).mkdir()
    else:
        (folder / extra).write_text("keep")
        _age(folder / extra, 400)
    assert cache.megacache_save() is True
    assert len(list(folder.iterdir())) == 4 and _emptied(control)


@pytest.mark.parametrize("names", ((), (".lock",), ("manifest.json",), ("manifest.json", ".lock"), ("index",)))
def test_a_folder_of_another_program_is_not_touched(cache, root, names):
    # UNSLOTH_MEGA_CACHE_DIR may name a folder in which others also use MD5 names and a manifest.json.
    folder = root / hashlib.md5(b"theirs").hexdigest()
    folder.mkdir(mode = 0o700)
    for name in names:
        (folder / name).write_text("{}")
        (folder / name).chmod(0o600)
        _age(folder / name, 400)
    _age(folder, 400)
    assert cache.megacache_save() is True
    assert sorted(p.name for p in folder.iterdir()) == sorted(names)


@pytest.mark.skipif(os.name != "posix", reason = "POSIX symlinks, modes and owners")
@pytest.mark.parametrize("kind", ("symlink", "writable", "foreign"))
def test_an_untrusted_folder_stays(cache, root, tmp_path, monkeypatch, kind):
    name = "a" * 32
    folder = _seed(tmp_path if kind == "symlink" else root, name, 400)
    control = _seed(root, "b" * 32, 400)
    if kind == "symlink":
        (root / name).symlink_to(folder, target_is_directory = True)
    elif kind == "writable":
        folder.chmod(0o770)
    else:
        patched = os.lstat

        def foreign(path, *args, **kwargs):
            info = patched(path, *args, **kwargs)
            if os.fspath(path) != str(folder):
                return info
            return os.stat_result((*info[:4], os.geteuid() + 1, *info[5:]))

        monkeypatch.setattr(os, "lstat", foreign)
    assert cache.megacache_save() is True
    assert len(list(folder.iterdir())) == 3 and _emptied(control)


@pytest.mark.skipif(os.name != "posix", reason = "POSIX symlinks")
def test_a_folder_with_a_linked_file_stays(cache, root, tmp_path):
    outside = tmp_path / "outside"
    outside.write_bytes(b"keep")
    folder = _seed(root, "a" * 32, 400)
    link = folder / "megacache.bin"
    link.symlink_to(outside)
    os.utime(link, (1, 1), follow_symlinks = False)
    assert cache.megacache_save() is True
    assert len(list(folder.iterdir())) == 4 and outside.read_bytes() == b"keep"


def test_a_file_that_cannot_be_removed_leaves_a_bundle_that_loads(cache, root, monkeypatch):
    # Windows refuses to unlink a file that another process reads.
    folder, unlink = _seed(root, "a" * 32, 400), os.unlink

    def refuse(path, *args, **kwargs):
        if os.path.basename(path) == "manifest.json":
            raise PermissionError(13, "in use")
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(cache.os, "unlink", refuse)
    assert cache.megacache_save() is True
    monkeypatch.undo()
    assert cache._read_disk_bundle(str(folder), str(folder / "manifest.json"))[0] is not None


def test_a_folder_in_use_is_skipped_without_waiting(cache, root):
    busy, free = _seed(root, "a" * 32, 400), _seed(root, "b" * 32, 300)
    holder = cache._platform_lock(str(busy / ".lock"))
    holder.acquire()
    try:
        started = time.monotonic()
        assert cache.megacache_save() is True
        assert time.monotonic() - started < 20  # the save lock would wait 60 s
    finally:
        holder.release()
    assert (busy / _BUNDLE).exists() and _emptied(free)


def test_a_waiting_saver_keeps_the_only_lock(cache, root):
    # A lock file made anew would let two savers in at once.
    folder = _seed(root, "a" * 32, 400)
    unlink, seen = os.unlink, []

    def watched(path, *args, **kwargs):
        seen.append(os.path.basename(path))
        unlink(path, *args, **kwargs)

    cache.os = types.SimpleNamespace(**{**vars(os), "unlink": watched})
    assert cache.megacache_save() is True
    assert _emptied(folder) and ".lock" not in seen and "manifest.json" in seen


def test_a_folder_loaded_after_the_listing_stays(cache, root):
    folder = _seed(root, "a" * 32, 400)
    real_lock = cache._key_lock

    def loaded_meanwhile(directory, timeout = None):
        if directory == str(folder):
            os.utime(folder / "manifest.json")
        return real_lock(directory, timeout)

    cache._key_lock = loaded_meanwhile
    assert cache.megacache_save() is True
    assert (folder / "manifest.json").exists()
    assert (folder / _BUNDLE).exists()


def test_a_leftover_without_a_manifest_goes_by_its_other_files(cache, root):
    old, new = _seed(root, "a" * 32, 31), _seed(root, "b" * 32, 29)
    for folder in (old, new):
        (folder / "manifest.json").unlink()
        (folder / _BUNDLE).rename(folder / f"{_BUNDLE}.tmp.123")
    assert cache.megacache_save() is True
    assert _emptied(old) and not _emptied(new)


def test_a_failing_clean_up_does_not_fail_the_save(cache, root, monkeypatch):
    old = _seed(root, "a" * 32, 400)

    def refuse(*args):
        raise RuntimeError("no")

    monkeypatch.setattr(cache, "_remove_bundle", refuse)
    assert cache.megacache_save() is True
    assert (old / _BUNDLE).exists() and (root / _CURRENT / "manifest.json").exists()


_WRITER = """
import importlib.util, os, sys, time, types
path, root, key, go = sys.argv[1:]
spec = importlib.util.spec_from_file_location("writer", path)
cc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cc)
sys.modules["torch"] = types.SimpleNamespace(compiler = types.SimpleNamespace(
    load_cache_artifacts = lambda data: {}, save_cache_artifacts = lambda: (key.encode(), {})))
os.environ.update(UNSLOTH_MEGA_CACHE = "1", UNSLOTH_MEGA_CACHE_DIR = root)
cc._is_trusted_directory = lambda path, allow_missing = True: os.path.isdir(path) or allow_missing
cc._environment_fingerprint = dict
cc._last_use = lambda info: info.st_mtime
cc._STATE.update(armed = True, loaded_key = key)
print("ready", flush = True)
while not os.path.exists(go):
    time.sleep(0.001)
print(cc.megacache_save())
"""


def test_processes_saving_and_cleaning_at_once(root, tmp_path):
    for index in range(40):
        _seed(root, f"{index:032x}", 40 + index)
    go = tmp_path / "go"
    # Two savers of a fresh key, and one that saves into a folder the others are removing.
    keys = ("e" * 32, "f" * 32, f"{39:032x}")
    writers = [
        subprocess.Popen([sys.executable, "-I", "-c", _WRITER, str(_COMPILE_CACHE_PATH), str(root), key, str(go)],
                         stdout = subprocess.PIPE, stderr = subprocess.PIPE, text = True)
        for key in keys
    ]
    for writer in writers:
        assert writer.stdout.readline().strip() == "ready"
    go.touch()
    results = []
    for writer in writers:
        out, err = writer.communicate(timeout = 120)
        assert writer.returncode == 0 and not err, err
        results.append(out.strip())
    assert results[:2] == ["True", "True"]
    kept = {folder.name for folder in root.iterdir() if (folder / "manifest.json").exists()}
    assert set(keys[:2]) <= kept <= set(keys)
    for name in kept:
        manifest = json.loads((root / name / "manifest.json").read_text())
        data = (root / name / manifest["bundle"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == manifest["sha256"]


def test_ranks_of_one_job_that_save_at_the_same_moment(root, tmp_path):
    for index in range(40):
        _seed(root, f"{index:032x}", 40 + index)
    go = tmp_path / "go"
    ranks = [
        subprocess.Popen([sys.executable, "-I", "-c", _WRITER, str(_COMPILE_CACHE_PATH), str(root), "e" * 32, str(go)],
                         stdout = subprocess.PIPE, stderr = subprocess.PIPE, text = True)
        for _ in range(4)
    ]
    for rank in ranks:
        assert rank.stdout.readline().strip() == "ready"
    go.touch()
    outputs = [rank.communicate(timeout = 120) for rank in ranks]
    assert all(rank.returncode == 0 for rank in ranks) and not any(err for _, err in outputs), outputs
    assert "True" in [out.strip() for out, _ in outputs]
    assert (root / ("e" * 32) / "manifest.json").exists()
    assert not [folder for folder in root.iterdir() if (folder / _BUNDLE).exists()]
