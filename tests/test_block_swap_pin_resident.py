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

"""Page-locking the packed host layers costs no RAM for pages that are in RAM already, so a host with swap locks them too;
the system reserve stays free or swappable. CPU only: cudaHostRegister is faked."""

import importlib.util
import mmap
import os
import sys
import types

import pytest
import torch

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_dspec = importlib.util.spec_from_file_location(
    "unsloth_zoo.block_swap_disk", os.path.join(_HERE, "unsloth_zoo", "block_swap_disk.py"))
_dmod = importlib.util.module_from_spec(_dspec)
_dspec.loader.exec_module(_dmod)
sys.modules.setdefault("unsloth_zoo.block_swap_disk", _dmod)
_spec = importlib.util.spec_from_file_location(
    "block_swap_pin_resident_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

GiB = 1 << 30
posix_only = pytest.mark.skipif(os.name == "nt", reason = "the Windows budget also depends on the page file")


def _host(monkeypatch, total, available, swap = True):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    monkeypatch.delenv("UNSLOTH_OFFLOAD_PIN_RESIDENT", raising = False)
    monkeypatch.setattr(_mod, "_host_memory", lambda: (int(total), int(available)))
    monkeypatch.setattr(_mod, "_host_swaps", lambda: swap)


class _Block:
    disk = None

    def __init__(self, n):
        self.sizes = {"cpu": n}

    def nbytes(self):
        return sum(self.sizes.values())

    def pack(self, regions):
        for r in regions.values():
            r.fill_(7)


class _Swap:
    def __init__(self, n_blocks, block):
        self.blocks = [_Block(block) for _ in range(n_blocks)]
        self._vram, self._to_spill, self._compress = set(), set(), False
        self._disk_tier, self._chunks, self.pinned_bytes, self.depth = None, [], 0, 1

    _off_host = _to_disk = lambda self, k, b = None: False
    _release = _publish_packed = lambda self, x: None


def test_resident_bytes_counts_only_pages_in_ram():
    n = 64 << 20
    # Straight from the OS: torch.empty can reuse written heap pages (CPU training turns glibc's mmap off), and it
    # writes every page in deterministic mode.
    buf = torch.frombuffer(mmap.mmap(-1, n), dtype = torch.uint8)
    buf[:n // 2].fill_(1)
    held = _mod._resident_bytes(buf, n)
    assert n // 2 <= held <= n // 2 + (4 << 20)
    assert _mod._resident_bytes(buf, n // 2) == n // 2
    assert _mod._resident_bytes(buf, 0) == 0


@posix_only
@pytest.mark.parametrize("available, resident, locked", [
    (12, 14, 14),        # the reserve (4.8) is free: every layer
    (2, 14, 11.2),       # 2.8 short of the reserve: that much stays swappable
    (12, 6, 13.2),       # 8 swapped out: locking them would take RAM back
    (-10, 14, 0),
])
def test_registration_budget_on_a_host_with_swap(monkeypatch, available, resident, locked):
    _host(monkeypatch, 32 * GiB, available * GiB)
    monkeypatch.setattr(_mod, "_resident_bytes", lambda buf, n: int(resident * GiB))
    budget = _mod._registration_budget(14 * GiB, [(None, 14 * GiB)])
    assert max(0, min(budget, 14 * GiB)) / GiB == pytest.approx(locked, abs = 1e-6)


@posix_only
def test_switch_credits_nothing(monkeypatch):
    _host(monkeypatch, 32 * GiB, 12 * GiB)
    monkeypatch.setenv("UNSLOTH_OFFLOAD_PIN_RESIDENT", "0")
    buf = torch.ones(1 << 20, dtype = torch.uint8)
    assert _mod._registration_budget(14 * GiB, [(buf, buf.numel())]) == _mod._pin_budget()


@posix_only
@pytest.mark.parametrize("free, want", [(0, 8), (-3, 5), (-9, 0)])
@pytest.mark.parametrize("per_block", [False, True])
def test_layers_in_ram_are_locked_beside_swap(monkeypatch, free, want, per_block):
    block = 1 << 20
    calls = []
    monkeypatch.setattr(_mod, "_Registered", lambda buf, n, offset = 0: calls.append((offset, n)) or n)
    monkeypatch.setattr(_mod, "_can_register", lambda: True)
    monkeypatch.setattr(_mod, "_host_swaps", lambda: True)
    monkeypatch.setattr(_mod, "_pin_budget", lambda: free * block)
    sw = _Swap(8, block)
    if per_block:
        sw._pin_blocks = types.MethodType(_mod.BlockSwap._pin_blocks, sw)
        bufs = [torch.ones(block, dtype = torch.uint8) for _ in range(8)]
        sw._pin_blocks(bufs)
    else:
        assert _mod.BlockSwap._pack_registered(sw)
    assert sw.pinned_bytes == want * block


def test_windows_credits_the_working_set(monkeypatch):
    from unsloth_zoo import integrated_device

    status = types.SimpleNamespace(ullTotalPhys = 32 * GiB, ullAvailPhys = 9 * GiB, ullTotalPageFile = 40 * GiB,
                                   ullAvailPageFile = 12 * GiB)
    monkeypatch.setattr(_mod, "os", types.SimpleNamespace(name = "nt", environ = dict(os.environ)))
    monkeypatch.setattr(integrated_device, "_windows_memory_status", lambda: status)
    monkeypatch.setattr(_mod, "_discrete_host", lambda: True)
    _host(monkeypatch, status.ullTotalPhys, status.ullAvailPhys)
    for resident, want in ((14, 14), (4, 8.2), (0, 4.2)):
        monkeypatch.setattr(_mod, "_resident_bytes", lambda buf, n: resident * GiB)
        assert _mod._registration_budget(14 * GiB, [(None, 14 * GiB)]) / GiB == pytest.approx(want, abs = 1e-6)
    status.ullAvailPhys = 2 * GiB
    _host(monkeypatch, status.ullTotalPhys, status.ullAvailPhys)
    for resident, want in ((14, 11.2), (0, 0)):
        monkeypatch.setattr(_mod, "_resident_bytes", lambda buf, n: resident * GiB)
        assert _mod._registration_budget(14 * GiB, [(None, 14 * GiB)]) / GiB == pytest.approx(want, abs = 1e-6)
    status.ullAvailPageFile = 4 * GiB
    assert _mod._registration_budget(14 * GiB, [(None, 14 * GiB)]) == 0
