# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""patching_utils.use_one_triton_cache_dir: kernels used before and after the first compile share Triton's own folder."""

import os
from types import SimpleNamespace

import pytest

from unsloth_zoo import patching_utils


@pytest.fixture(autouse = True)
def _home(monkeypatch, tmp_path):
    for name in ("TRITON_CACHE_DIR", "UNSLOTH_ONE_TRITON_CACHE"):
        monkeypatch.setenv(name, "")   # so that monkeypatch also restores what the code under test sets
        monkeypatch.delenv(name)
    monkeypatch.setenv("TRITON_HOME", str(tmp_path))
    return tmp_path


def test_named_before_torch_picks_the_temporary_folder(_home):
    cache_dir_utils = pytest.importorskip("torch._inductor.runtime.cache_dir_utils")
    want = os.path.join(str(_home), ".triton", "cache")
    assert cache_dir_utils.triton_cache_dir(0) != want   # torch alone
    assert patching_utils.use_one_triton_cache_dir()
    assert os.environ["TRITON_CACHE_DIR"] == want == cache_dir_utils.triton_cache_dir(0)
    assert os.listdir(want) == []


def test_patch_torch_compile_applies_it(_home):
    patching_utils.patch_torch_compile(debug = False)
    assert os.environ["TRITON_CACHE_DIR"] == os.path.join(str(_home), ".triton", "cache")


def test_a_users_folder_stays(monkeypatch, _home):
    monkeypatch.setenv("TRITON_CACHE_DIR", "/elsewhere")
    assert not patching_utils.use_one_triton_cache_dir()
    assert os.environ["TRITON_CACHE_DIR"] == "/elsewhere" and not os.listdir(_home)


def test_off_switch(monkeypatch, _home):
    monkeypatch.setenv("UNSLOTH_ONE_TRITON_CACHE", "0")
    assert not patching_utils.use_one_triton_cache_dir()
    assert "TRITON_CACHE_DIR" not in os.environ and not os.listdir(_home)


def test_a_home_that_cannot_be_written_changes_nothing(monkeypatch, _home):
    (_home / "file").write_text("")
    monkeypatch.setenv("TRITON_HOME", str(_home / "file"))   # a file where the folder should go: fails for root too
    assert not patching_utils.use_one_triton_cache_dir()
    assert "TRITON_CACHE_DIR" not in os.environ


@pytest.mark.parametrize("flags, applied", [(8, False), (0, True)])
def test_a_home_mounted_noexec_changes_nothing(monkeypatch, _home, flags, applied):
    monkeypatch.setattr(os, "ST_NOEXEC", 8, raising = False)
    monkeypatch.setattr(os, "statvfs", lambda path: SimpleNamespace(f_flag = flags), raising = False)
    assert patching_utils.use_one_triton_cache_dir() is applied
    assert ("TRITON_CACHE_DIR" in os.environ) is applied
