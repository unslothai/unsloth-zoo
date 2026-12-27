# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Files of one repo that start together on an empty cache all write refs/main; Windows refuses some of them."""

import json
import subprocess
import sys

import pytest

file_download = pytest.importorskip("huggingface_hub.file_download")

from unsloth_zoo_downloads import hf_xet_fallback as xf

NAME = "_cache_commit_hash_for_specific_revision"
COMMIT = "a" * 40


@pytest.fixture
def share(monkeypatch):
    def install(write, platform = "win32"):
        monkeypatch.setattr(file_download, NAME, write)
        monkeypatch.setattr(xf.sys, "platform", platform)
        monkeypatch.setattr(xf, "_REF_PAUSES", (0.0, 0.0, 0.0))
        xf._share_the_ref_on_windows()
        return getattr(file_download, NAME)

    return install


def _refused(path):
    return PermissionError(13, "Access is denied", str(path))


def test_a_refused_write_is_tried_again(share, tmp_path):
    calls = []

    def write(folder, revision, commit):
        calls.append(revision)
        if len(calls) < 3:
            raise _refused(tmp_path / "refs" / "main")

    share(write)(str(tmp_path), "main", COMMIT)
    assert calls == ["main"] * 3


def test_a_ref_that_already_holds_the_commit_is_enough(share, tmp_path):
    (tmp_path / "refs").mkdir()
    left_over = tmp_path / "refs" / "main.12345678.tmp"
    left_over.write_text(COMMIT)
    calls = []

    def write(folder, revision, commit):
        calls.append(revision)
        (tmp_path / "refs" / "main").write_text(COMMIT)  # the other process
        raise _refused(left_over)

    share(write)(str(tmp_path), "main", COMMIT)
    assert calls == ["main"]
    assert not left_over.exists(), "the hub would list it as a branch of its own"


def test_a_left_over_that_is_in_use_does_not_end_the_retries(share, tmp_path, monkeypatch):
    left_over = tmp_path / "refs" / "main.12345678.tmp"
    calls = []

    def write(folder, revision, commit):
        calls.append(revision)
        if len(calls) < 3:
            raise _refused(left_over)

    def unlink(self, missing_ok = False):
        raise _refused(self)

    monkeypatch.setattr(xf.Path, "unlink", unlink)
    share(write)(str(tmp_path), "main", COMMIT)
    assert calls == ["main"] * 3


@pytest.mark.parametrize("other", [None, "b" * 40], ids = ["no ref", "an older commit"])
def test_a_folder_that_cannot_be_written_ends_with_its_error(share, tmp_path, other):
    if other:
        (tmp_path / "refs").mkdir()
        (tmp_path / "refs" / "main").write_text(other)
    calls = []

    def write(folder, revision, commit):
        calls.append(revision)
        raise _refused(tmp_path / "refs" / "main")

    with pytest.raises(PermissionError, match = "Access is denied"):
        share(write)(str(tmp_path), "main", COMMIT)
    assert len(calls) == 4


def test_no_other_error_is_tried_again(share, tmp_path):
    calls = []

    def write(folder, revision, commit):
        calls.append(revision)
        raise OSError(28, "No space left on device")

    with pytest.raises(OSError, match = "No space left"):
        share(write)(str(tmp_path), "main", COMMIT)
    assert calls == ["main"]


@pytest.mark.parametrize("platform", ["linux", "darwin"])
def test_other_systems_keep_the_hubs_own_function(share, platform):
    write = lambda *args: None  # noqa: E731
    assert share(write, platform) is write


WRITER = """
import json, sys, time, traceback
from pathlib import Path
from huggingface_hub import file_download
from unsloth_zoo_downloads import hf_xet_fallback as xf
root, me, rounds, patched = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1"
if patched:
    xf._share_the_ref_on_windows()
refused = []
print("ready", flush = True)
for line in sys.stdin:
    folder = root / f"round{int(line)}"
    while not (folder / "go").exists():
        pass
    try:
        file_download._cache_commit_hash_for_specific_revision(str(folder), "main", "a" * 40)
    except Exception:
        refused.append(traceback.format_exc())
    print("done", flush = True)
    if int(line) == rounds - 1:
        break
print(json.dumps(refused), flush = True)
"""


def race(root, rounds = 60, processes = 8, patched = True):
    """The tracebacks of `processes` that write one ref of an empty cache at the same moment, `rounds` times."""
    writers = [
        subprocess.Popen(
            [sys.executable, "-c", WRITER, str(root), str(i), str(rounds), "1" if patched else "0"],
            stdin = subprocess.PIPE, stdout = subprocess.PIPE, text = True,
        )
        for i in range(processes)
    ]
    try:
        for w in writers:
            assert w.stdout.readline().strip() == "ready"
        for i in range(rounds):
            folder = root / f"round{i}"
            folder.mkdir()
            for w in writers:
                w.stdin.write(f"{i}\n")
                w.stdin.flush()
            (folder / "go").write_bytes(b"")
            for w in writers:
                assert w.stdout.readline().strip() == "done"
            if patched:
                assert (folder / "refs" / "main").read_text() == "a" * 40
                assert [p.name for p in (folder / "refs").iterdir()] == ["main"]
        return [e for w in writers for e in json.loads(w.stdout.readline())]
    finally:
        for w in writers:
            w.stdin.close()
            w.stdout.close()
            w.kill()
            w.wait()


def test_eight_processes_write_one_ref_of_an_empty_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(xf.Path(xf.__file__).resolve().parents[1]))
    assert race(tmp_path) == []
