# Unsloth Zoo - Utilities for Unsloth
# Copyright 2023-present Daniel Han-Chen, Michael Han-Chen & the Unsloth team. All rights reserved.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""The native CPU stochastic rounding step must not load a .so from an extension cache other accounts can write."""
import hashlib
import os
import sys

import pytest
import torch

pytestmark = pytest.mark.skipif(os.name != "posix", reason = "POSIX permissions")

from unsloth_zoo.cpu import stochastic_rounding_native as native


def _key():
    return hashlib.sha256("\n".join([native._SOURCE, torch.__version__, sys.version, native._cpu_key(),
                                     os.environ.get("CXX", "")]).encode()).hexdigest()[:16]


def _run(tmp_path, monkeypatch):
    shared = tmp_path / "shared"  # e.g. TORCH_EXTENSIONS_DIR=/scratch/torch_extensions, writable by everyone
    planted_root = shared / "unsloth_cpu_sr"
    planted_root.mkdir(parents = True)
    planted = planted_root / f"unsloth_cpu_sr_{_key()}.so"
    planted.write_bytes(b"planted by another account")
    os.chmod(shared, 0o777)
    os.chmod(planted_root, 0o777)
    # Stand in for the root-owned shared base / foreign-owned folder (tests cannot chown): another uid owns them.
    real_lstat, real_stat = os.lstat, os.stat

    def foreign(fn):
        def wrapper(path, *a, **k):
            st = fn(path, *a, **k)
            if os.path.abspath(os.fspath(path)) in (str(shared), str(planted_root)):
                values = list(st)
                values[4] = os.geteuid() + 1  # st_uid
                return os.stat_result(values)
            return st
        return wrapper

    monkeypatch.setattr(os, "lstat", foreign(real_lstat))
    monkeypatch.setattr(os, "stat", foreign(real_stat))
    default = tmp_path / "home_cache" / "torch_extensions"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(shared))
    from torch.utils import cpp_extension
    monkeypatch.setattr(cpp_extension, "get_default_build_root", lambda: str(default))
    loaded, built = [], []
    monkeypatch.setattr(native, "_build", lambda path: (built.append(path), open(path, "wb").close()))
    monkeypatch.setattr(torch.ops, "load_library", lambda path: loaded.append(path))
    native._load.cache_clear()
    try:
        native._load()
    finally:
        native._load.cache_clear()
    return str(planted), str(default), loaded, built


def test_peer_writable_extension_cache_is_not_loaded(tmp_path, monkeypatch):
    planted, default, loaded, built = _run(tmp_path, monkeypatch)
    assert planted not in loaded, f"loaded a .so another account planted: {loaded}"
    assert loaded and loaded[0].startswith(default + os.sep)
    assert (os.stat(os.path.dirname(loaded[0])).st_mode & 0o777) == 0o700


def test_private_cache_is_reused_without_rebuild(tmp_path, monkeypatch):
    base = tmp_path / "ext"
    (base / "unsloth_cpu_sr").mkdir(parents = True, mode = 0o755)  # a cache made before this check
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(base))
    loaded, built = [], []
    monkeypatch.setattr(native, "_build", lambda path: (built.append(path), open(path, "wb").close()))
    monkeypatch.setattr(torch.ops, "load_library", lambda path: loaded.append(path))
    for _ in range(2):
        native._load.cache_clear()
        native._load()
    native._load.cache_clear()
    assert len(built) == 1 and len(loaded) == 2 and loaded[0] == loaded[1]
    assert loaded[0].startswith(str(base / "unsloth_cpu_sr") + os.sep)
    assert (os.stat(base / "unsloth_cpu_sr").st_mode & 0o777) == 0o700
