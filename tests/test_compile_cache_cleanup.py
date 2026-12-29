# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""A save removes key folders nobody has used for a long time, and nothing else."""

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
    module._STATE.update(armed = True, loaded_key = _CURRENT)
    return module


def _seed(root, name, days, size = 10):
    folder = root / name
    folder.mkdir(mode = 0o700)
    data = b"x" * size
    (folder / "megacache-seed.bin").write_bytes(data)
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({"bundle": "megacache-seed.bin", "sha256": hashlib.sha256(data).hexdigest()}))
    (folder / ".lock").touch(mode = 0o600)
    for file in folder.iterdir():
        file.chmod(0o600)
    _age(manifest, days)
    return folder


def _age(path, days):
    then = time.time() - days * _DAY
    os.utime(path, (then, then))


def test_a_save_removes_only_folders_unused_for_a_month(cache, root):
    old, older, recent = _seed(root, "a" * 32, 31), _seed(root, "b" * 32, 400), _seed(root, "d" * 32, 29)
    assert cache.megacache_save() is True
    assert not old.exists() and not older.exists()
    assert (recent / "manifest.json").exists() and (recent / "megacache-seed.bin").exists()
    assert (root / _CURRENT / "manifest.json").exists()


def test_without_a_save_nothing_is_removed(cache, root, monkeypatch):
    old = _seed(root, "a" * 32, 400)
    _load_module()
    assert cache.megacache_load("llama") is False
    monkeypatch.setattr(sys.modules["torch"].compiler, "save_cache_artifacts", lambda: None)
    assert cache.megacache_save() is False
    assert (old / "megacache-seed.bin").exists()


def test_a_load_hit_keeps_the_folder_for_another_month(cache, root):
    used = _seed(root, _CURRENT, 400)
    assert cache.megacache_load("llama") is True
    assert time.time() - (used / "manifest.json").stat().st_mtime < _DAY
    cache._STATE["loaded_key"] = "e" * 32
    assert cache.megacache_save() is True
    assert (used / "megacache-seed.bin").exists()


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
    assert all((folder / "megacache-seed.bin").exists() for folder in folders)


def test_the_key_this_process_loaded_stays(cache, root):
    loaded = _seed(root, "a" * 32, 400)
    cache._STATE["loaded_key"] = "a" * 32
    assert cache._save_key(_CURRENT, []) is True
    assert loaded.exists()


@pytest.mark.parametrize("name", ("notes", "A" * 32, "a" * 31, "a" * 33, "a" * 32 + ".bak"))
def test_other_names_stay(cache, root, name):
    folder = _seed(root, name, 400)
    control = _seed(root, "b" * 32, 400)
    assert cache.megacache_save() is True
    assert len(list(folder.iterdir())) == 3 and not control.exists()


def test_files_of_others_inside_a_key_folder_stay(cache, root):
    folder = _seed(root, "a" * 32, 400)
    (folder / "mine.txt").write_text("keep")
    (folder / "megacache-dir").mkdir()
    assert cache.megacache_save() is True
    assert sorted(p.name for p in folder.iterdir()) == ["megacache-dir", "mine.txt"]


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
    assert len(list(folder.iterdir())) == 3 and not control.exists()


@pytest.mark.skipif(os.name != "posix", reason = "POSIX symlinks")
def test_a_linked_file_loses_only_the_link(cache, root, tmp_path):
    outside = tmp_path / "outside"
    outside.write_bytes(b"keep")
    folder = _seed(root, "a" * 32, 400)
    (folder / "megacache-link.bin").symlink_to(outside)
    assert cache.megacache_save() is True
    assert not folder.exists() and outside.read_bytes() == b"keep"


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
    assert (busy / "megacache-seed.bin").exists() and not free.exists()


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
    assert (folder / "megacache-seed.bin").exists()


def test_a_leftover_without_a_manifest_goes_by_the_folders_time(cache, root):
    old, new = _seed(root, "a" * 32, 1), _seed(root, "b" * 32, 1)
    for folder in (old, new):
        (folder / "manifest.json").unlink()
    _age(old, 31)
    if time.time() - old.stat().st_mtime < 30 * _DAY:
        pytest.skip("this file system does not set folder times")
    assert cache.megacache_save() is True
    assert not old.exists() and new.exists()


def test_a_failing_clean_up_does_not_fail_the_save(cache, root, monkeypatch):
    old = _seed(root, "a" * 32, 400)

    def refuse(*args):
        raise RuntimeError("no")

    monkeypatch.setattr(cache, "_remove_key_folder", refuse, raising = False)
    assert cache.megacache_save() is True
    assert old.exists() and (root / _CURRENT / "manifest.json").exists()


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
