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

"""The native CPU stochastic rounding build tries the C++ standard torch's headers need first."""

import os
import subprocess

import pytest
import torch

native = pytest.importorskip("unsloth_zoo.cpu.stochastic_rounding_native")


@pytest.mark.parametrize("version, first", [
    ("2.6.0", "-std=c++17"), ("2.11.0+cpu", "-std=c++17"), ("2.12.0+cpu", "-std=c++20"),
    ("2.15.0+cu130", "-std=c++20"), ("3.0.0", "-std=c++20"), ("weird", "-std=c++20"),
])
def test_standard_order_follows_torch(monkeypatch, version, first):
    monkeypatch.setattr(torch, "__version__", version)
    order = native._cxx_standards()
    assert order[0] == first and set(order) == {"-std=c++17", "-std=c++20"}


def _record_build(monkeypatch, tmp_path, works):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        ok = works(cmd)
        if ok:
            with open(cmd[cmd.index("-o") + 1], "wb") as fh:
                fh.write(b"\0")
        return subprocess.CompletedProcess(cmd, 0 if ok else 1, "", "" if ok else "error")

    monkeypatch.setattr(native.subprocess, "run", fake_run)
    native._build(str(tmp_path / "sr.so"))
    return calls


@pytest.mark.skipif(os.name == "nt", reason = "the Windows build has its own MSVC command list")
def test_current_torch_builds_with_one_compile(monkeypatch, tmp_path):
    monkeypatch.setattr(torch, "__version__", "2.15.0+cpu")
    calls = _record_build(monkeypatch, tmp_path, lambda cmd: "-std=c++20" in cmd)
    assert len(calls) == 1 and "-std=c++20" in calls[0]
    assert (tmp_path / "sr.so").is_file()


@pytest.mark.skipif(os.name == "nt", reason = "the Windows build has its own MSVC command list")
def test_old_torch_keeps_cxx17_first_and_falls_back(monkeypatch, tmp_path):
    monkeypatch.setattr(torch, "__version__", "2.8.0")
    calls = _record_build(monkeypatch, tmp_path, lambda cmd: "-std=c++17" in cmd)
    assert len(calls) == 1 and "-std=c++17" in calls[0]
    calls = _record_build(monkeypatch, tmp_path, lambda cmd: "-std=c++20" in cmd and not any(
        a.startswith(("-march", "-mcpu")) for a in cmd))
    assert [("-std=c++20" in c) for c in calls] == [False, False, True, True]
