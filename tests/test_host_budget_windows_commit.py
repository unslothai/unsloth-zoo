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

"""Windows host budget: available RAM is capped by the commit headroom (commit limit less commit charge)."""

import os
import sys
from types import SimpleNamespace

import pytest

GiB = 1 << 30
ENV = "UNSLOTH_HOST_BUDGET_COMMIT"


@pytest.fixture
def host(monkeypatch):
    """psutil sees 64 GiB with 48 GiB physically free; no cgroup binds."""
    import psutil
    from unsloth_zoo import memory_budget as mb

    monkeypatch.setattr(psutil, "virtual_memory", lambda: SimpleNamespace(total = 64 * GiB, available = 48 * GiB))
    monkeypatch.setattr(mb, "_cgroup_memory_bounds", lambda: (None, None))
    monkeypatch.delenv(ENV, raising = False)
    return mb


def _fake_windows(monkeypatch, mb, avail_commit, total_commit = 80 * GiB):
    """os.name 'nt' and a kernel32.GlobalMemoryStatusEx that fills the given commit numbers."""
    import ctypes

    def global_memory_status_ex(ref):
        status = ref._obj
        status.ullTotalPhys, status.ullAvailPhys = 64 * GiB, 48 * GiB
        status.ullTotalPageFile, status.ullAvailPageFile = total_commit, avail_commit
        return 1

    kernel32 = SimpleNamespace(GlobalMemoryStatusEx = global_memory_status_ex)
    monkeypatch.setattr(ctypes, "windll", SimpleNamespace(kernel32 = kernel32), raising = False)
    monkeypatch.setattr(mb.os, "name", "nt")


def test_commit_headroom_caps_available(host, monkeypatch):
    # 48 GiB of RAM is free, but only 6 GiB more can be committed (small page file, high commit charge).
    _fake_windows(monkeypatch, host, avail_commit = 6 * GiB)
    assert host.host_memory_bytes() == (64 * GiB, 6 * GiB)
    assert host._host_target_gb() == 3.0


def test_commit_headroom_above_free_ram_changes_nothing(host, monkeypatch):
    _fake_windows(monkeypatch, host, avail_commit = 70 * GiB)
    assert host.host_memory_bytes() == (64 * GiB, 48 * GiB)


def test_kill_switch_restores_physical_reading(host, monkeypatch):
    _fake_windows(monkeypatch, host, avail_commit = 6 * GiB)
    monkeypatch.setenv(ENV, "0")
    assert host.host_memory_bytes() == (64 * GiB, 48 * GiB)


def test_unreadable_status_keeps_physical_reading(host, monkeypatch):
    _fake_windows(monkeypatch, host, avail_commit = 6 * GiB, total_commit = 0)
    assert host.host_memory_bytes() == (64 * GiB, 48 * GiB)


@pytest.mark.skipif(os.name == "nt", reason = "asserts the non Windows reading")
def test_other_platforms_untouched(host):
    assert host._windows_commit_headroom() is None
    assert host.host_memory_bytes() == (64 * GiB, 48 * GiB)


@pytest.mark.skipif(sys.platform != "win32", reason = "real GlobalMemoryStatusEx")
def test_real_windows_reading_is_positive(monkeypatch):
    from unsloth_zoo import memory_budget as mb

    monkeypatch.delenv(ENV, raising = False)
    headroom = mb._windows_commit_headroom()
    assert headroom is not None and headroom > 0
    total, available = mb.host_memory_bytes()
    assert 0 < available <= headroom
