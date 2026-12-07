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

"""The Windows spill file holds model weights in a folder whose inherited ACL may let other accounts read it
(a shared volume picked for its free space): its handle must refuse every other open while it lives."""

import importlib.util
import os
import sys

import pytest
import torch

_HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_spec = importlib.util.spec_from_file_location(
    "block_swap_disk_share_under_test", os.path.join(_HERE, "unsloth_zoo", "block_swap_disk.py"))
_disk = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_disk)


class _Kernel32:
    def __init__(self):
        self.calls = []

    def CreateFileW(self, path, access, share, sa, disposition, flags, template):
        self.calls.append((path, share, disposition, flags))
        return 1234

    def CloseHandle(self, h):
        return True


def test_temporary_spill_handle_is_not_shared(monkeypatch, tmp_path):
    k = _Kernel32()
    monkeypatch.setattr(_disk, "_kernel32", lambda: k)
    f = _disk._WinFile(str(tmp_path / "spill.bin"), write = True, direct = True, temporary = True)
    _, share, disposition, flags = k.calls[-1]
    assert disposition == _disk._CREATE_NEW and flags & _disk._FLAG_DELETE_ON_CLOSE
    assert share == 0, f"spill file opened with share mode {share:#x}: other accounts can open and read it"
    f.close()


def test_checkpoint_reads_stay_shared(monkeypatch, tmp_path):
    # Reading a user's checkpoint must not lock it against other readers (another process, the HF cache).
    k = _Kernel32()
    monkeypatch.setattr(_disk, "_kernel32", lambda: k)
    _disk._WinFile(str(tmp_path / "model.safetensors")).close()
    assert k.calls[-1][1] == _disk._SHARE_ALL


@pytest.mark.skipif(sys.platform != "win32", reason = "real Windows sharing semantics")
def test_live_spill_refuses_a_second_open_on_windows(tmp_path):
    store = _disk.SpillFile(1 << 20, directory = str(tmp_path))
    src = torch.arange(256, dtype = torch.uint8).repeat(16)
    base = store.write_region([(src, 0)], src.nbytes)
    with pytest.raises(PermissionError):
        open(store.path, "rb")
    view, owner = _disk.read_bytes(store, base, src.nbytes)
    assert torch.equal(view, src)
    store.close()
    assert not os.path.exists(store.path)
    ckpt = tmp_path / "model.safetensors"
    ckpt.write_bytes(bytes(8192))
    f = _disk._CkptFile(str(ckpt))
    with open(ckpt, "rb") as other:
        assert len(other.read()) == 8192
    f.close()
