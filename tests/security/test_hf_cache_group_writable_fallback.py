# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.

"""Path.stat is patched: a real foreign owner needs root."""

import os
import pathlib
import stat

import pytest

from unsloth_zoo_downloads import hf_cache

pytestmark = pytest.mark.skipif(not hasattr(os, "getuid"), reason = "POSIX ownership check")


def _foreign(monkeypatch, *dirs):
    foreign = {str(d) for d in dirs}
    real_stat = pathlib.Path.stat

    def fake_stat(self, *args, **kwargs):
        st = real_stat(self, *args, **kwargs)
        if str(self) in foreign:
            fields = list(st)
            fields[stat.ST_UID] = os.getuid() + 1
            return os.stat_result(fields)
        return st

    monkeypatch.setattr(pathlib.Path, "stat", fake_stat)


def _scratch(tmp_path, mode):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    os.chmod(scratch, mode)
    return scratch


def test_group_writable_foreign_parent_refused(tmp_path, monkeypatch):
    scratch = _scratch(tmp_path, 0o2770)
    _foreign(monkeypatch, scratch)
    assert not hf_cache._is_safe_private_dir(scratch / "huggingface_user")


def test_existing_leaf_under_group_writable_foreign_parent_refused(tmp_path, monkeypatch):
    scratch = _scratch(tmp_path, 0o2770)
    (scratch / "huggingface_user").mkdir(mode = 0o700)
    _foreign(monkeypatch, scratch)
    assert not hf_cache._is_safe_private_dir(scratch / "huggingface_user")


def test_world_writable_existing_leaf_parent_refused(tmp_path, monkeypatch):
    scratch = _scratch(tmp_path, 0o777)
    (scratch / "huggingface_user").mkdir(mode = 0o700)
    _foreign(monkeypatch, scratch)
    assert not hf_cache._is_safe_private_dir(scratch / "huggingface_user")


def test_sticky_shared_tmp_still_accepted(tmp_path, monkeypatch):
    # /tmp and sticky group scratch must keep working.
    scratch = _scratch(tmp_path, 0o1777)
    _foreign(monkeypatch, scratch)
    leaf = scratch / "huggingface_user"
    assert hf_cache._is_safe_private_dir(leaf)
    assert stat.S_IMODE(os.stat(leaf).st_mode) == 0o700
    assert hf_cache._is_safe_private_dir(leaf)


def test_own_group_writable_parent_accepted(tmp_path):
    scratch = _scratch(tmp_path, 0o2775)
    assert hf_cache._is_safe_private_dir(scratch / "huggingface_user")
